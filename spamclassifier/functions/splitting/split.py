"""按随机种子去重，并划分训练集、验证集和测试集。

这个模块不依赖归一化代码：它接收任意可迭代数据集，返回三个新列表。
每次调用都使用独立的 ``random.Random(seed)``，不会读取或改变全局随机状态。

默认设置
--------
* 先去重：默认按元素本身判断重复，保留首次出现的样本。
* ``seed = 42``，记录在返回值中，并由流水线写入 manifest。
* ``validation_ratio = 0.1``、``test_ratio = 0.1``，即默认训练 : 验证 : 测试
  约为 8 : 1 : 1。
* 普通随机划分，不按标签分层。

去重规则
--------
``deduplicate_samples()`` 默认把“相等”的样本视为重复。通用数据集可以传入
``key`` 自定义“什么算重复”，传入 ``label`` 后还能检测同一个 key 对应不同标签
的冲突组。``conflict_policy="drop"``（默认）会整组丢弃冲突样本；
``"first"`` 则只保留首次出现的那个样本。所有被保留的样本维持原始相对顺序。

``NormalizedSample`` 的相等性包含标签，因此流水线会明确传入
``key=lambda s: s.text``、``label=lambda s: s.is_normal``，按归一化文本去重。

可复现的划分算法
----------------
记去重后样本数为 n：

1. 验证集、测试集数量分别按请求比例四舍五入（.5 向上），并保证至少各有
   1 条；若两者之和超过 n - 1，则从相对请求配额超出较多的一部分减少，
   直到训练集至少剩 1 条。
2. ``order = [0, 1, ..., n - 1]``。
3. ``random.Random(seed).shuffle(order)``。
4. ``order`` 的前 n_train 个索引为训练集，接着 n_validation 个为验证集，
   最后 n_test 个为测试集。

空数据集返回三个空列表；去重后少于 3 条时抛出 ``ValueError``，因为无法
同时保证三个子集都非空。
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Generic, TypeVar

__all__ = [
    "DEFAULT_SEED",
    "DEFAULT_TEST_RATIO",
    "DEFAULT_VALIDATION_RATIO",
    "DeduplicationStats",
    "DeduplicatedDataset",
    "DatasetSplit",
    "compute_split_counts",
    "deduplicate_samples",
    "split_dataset",
]

DEFAULT_SEED = 42
DEFAULT_VALIDATION_RATIO = 0.1
DEFAULT_TEST_RATIO = 0.1
CONFLICT_POLICIES = ("drop", "first")

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class DeduplicationStats:
    """去重过程的计数；各字段的含义见下。

    enabled: 是否实际执行了去重。
    input_count: 进入去重步骤的样本条数。
    unique_count: 不同 key 的种数（未启用去重时等于 input_count）。
    duplicate_count: 多余的重复行数，等于 input_count - unique_count。
    conflicting_group_count: 同一 key 出现不同标签的组数。
    conflict_dropped_count: 因冲突被整组丢弃的 key 种数（不是行数）；
        只有 ``conflict_policy="drop"`` 时才会大于 0。
    retained_count: 去重后交给随机划分的样本条数。
    """

    enabled: bool
    input_count: int
    unique_count: int
    duplicate_count: int
    conflicting_group_count: int
    conflict_dropped_count: int
    retained_count: int


@dataclass(frozen=True, slots=True)
class DeduplicatedDataset(Generic[T]):
    """去重保留的样本（按原始顺序）以及对应的计数。"""

    samples: list[T]
    statistics: DeduplicationStats


@dataclass(frozen=True, slots=True)
class DatasetSplit(Generic[T]):
    """三个划分列表、随机种子、请求比例和去重统计。"""

    train: list[T]
    validation: list[T]
    test: list[T]
    seed: int
    validation_ratio: float
    test_ratio: float
    deduplication: DeduplicationStats


@dataclass(slots=True)
class _DedupGroup(Generic[T]):
    """一个 key 分组；保留首次出现的样本及其标签。"""

    key: object
    first: T
    first_label: object
    count: int = 1
    has_conflict: bool = False


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int (bool is not accepted as a seed)")
    return seed


def _validate_ratio(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number between 0 and 1")
    ratio = float(value)
    if not math.isfinite(ratio) or not 0.0 < ratio < 1.0:
        raise ValueError(f"{name} must be finite and strictly between 0 and 1")
    return ratio


def _validate_conflict_policy(conflict_policy: str) -> str:
    if conflict_policy not in CONFLICT_POLICIES:
        raise ValueError("conflict_policy must be 'drop' or 'first'")
    return conflict_policy


def _materialize(samples: Iterable[T]) -> list[T]:
    # 单个字符串同样可迭代，但调用者通常是误把一条数据当成整个数据集。
    if isinstance(samples, (str, bytes, bytearray)):
        raise TypeError(
            "expected one dataset as an iterable of samples, not a single str/bytes value"
        )
    return list(samples)


def _groups_by_hash(
    keys: list[object], items: list[T], labels: list[object] | None
) -> dict[object, _DedupGroup[T]]:
    groups: dict[object, _DedupGroup[T]] = {}
    for index, key_value in enumerate(keys):
        item = items[index]
        label = None if labels is None else labels[index]
        group = groups.get(key_value)
        if group is None:
            groups[key_value] = _DedupGroup(key_value, item, label)
            continue
        group.count += 1
        if labels is not None and label != group.first_label:
            group.has_conflict = True
    return groups


def _groups_by_equality(
    keys: list[object], items: list[T], labels: list[object] | None
) -> list[_DedupGroup[T]]:
    # 列表、字典等不可哈希的对象走逐组相等比较；它们通常不会出现在大语料里。
    groups: list[_DedupGroup[T]] = []
    for index, key_value in enumerate(keys):
        item = items[index]
        label = None if labels is None else labels[index]
        group = next((g for g in groups if g.key == key_value), None)
        if group is None:
            groups.append(_DedupGroup(key_value, item, label))
            continue
        group.count += 1
        if labels is not None and label != group.first_label:
            group.has_conflict = True
    return groups


def deduplicate_samples(
    samples: Iterable[T],
    *,
    key: Callable[[T], object] | None = None,
    label: Callable[[T], object] | None = None,
    conflict_policy: str = "drop",
) -> DeduplicatedDataset[T]:
    """按 key 去重并返回保留下来的样本与计数。

    参数
    ----
    samples:
        任意样本可迭代对象；不修改输入。单个字符串或字节串会被拒绝。
    key:
        可选函数，返回用于判断重复的 key；结果应可哈希或支持相等比较。
        省略时直接使用样本本身。
    label:
        可选函数，返回样本标签。只有同一个 key 出现不同标签时才记为冲突；
        省略时不检测标签冲突。
    conflict_policy:
        ``"drop"`` 默认，整组丢弃有标签冲突的样本；``"first"`` 只保留首次
        出现的样本。没有传 ``label`` 时不会产生冲突。

    返回
    ----
    DeduplicatedDataset
        ``samples`` 是按首次出现顺序保留的列表；``statistics`` 是
        :class:`DeduplicationStats` 计数。

    说明
    ----
    非冲突重复组只保留第一条样本，即使后面的副本标签不同也不会替代它。
    对不可哈希的 key，会退化为逐个相等比较，正确性不变但复杂度为平方级。
    """
    key = key if key is not None else (lambda item: item)
    if not callable(key):
        raise TypeError("key must be callable or None")
    if label is not None and not callable(label):
        raise TypeError("label must be callable or None")
    policy = _validate_conflict_policy(conflict_policy)

    items = _materialize(samples)
    keys = [key(item) for item in items]
    labels = None if label is None else [label(item) for item in items]

    try:
        groups: list[_DedupGroup[T]] = list(_groups_by_hash(keys, items, labels).values())
    except TypeError:
        groups = _groups_by_equality(keys, items, labels)

    dropped = (
        sum(1 for group in groups if group.has_conflict)
        if policy == "drop"
        else 0
    )
    retained = [
        group.first
        for group in groups
        if not (policy == "drop" and group.has_conflict)
    ]
    statistics = DeduplicationStats(
        enabled=True,
        input_count=len(items),
        unique_count=len(groups),
        duplicate_count=len(items) - len(groups),
        conflicting_group_count=sum(1 for group in groups if group.has_conflict),
        conflict_dropped_count=dropped,
        retained_count=len(retained),
    )
    return DeduplicatedDataset(samples=retained, statistics=statistics)


def _clamp_counts(
    n_samples: int, validation_ratio: float, test_ratio: float
) -> tuple[int, int]:
    """分别四舍五入，并在三个子集都非空的前提下处理极端比例。"""
    n_validation = max(1, math.floor(n_samples * validation_ratio + 0.5))
    n_test = max(1, math.floor(n_samples * test_ratio + 0.5))

    # 默认比例和正常规模不会进入循环；这里只处理极小数据集或极端比例。
    while n_validation + n_test > n_samples - 1:
        if n_validation == 1:
            n_test -= 1
        elif n_test == 1:
            n_validation -= 1
        else:
            # 离各自请求配额更远的一部分先减少，平手时先减少验证集。
            validation_excess = n_validation - n_samples * validation_ratio
            test_excess = n_test - n_samples * test_ratio
            if validation_excess >= test_excess:
                n_validation -= 1
            else:
                n_test -= 1
    return n_validation, n_test


def compute_split_counts(
    n_samples: int,
    validation_ratio: float = DEFAULT_VALIDATION_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
) -> tuple[int, int, int]:
    """返回 ``(训练集数, 验证集数, 测试集数)``。

    ``n_samples`` 是去重后要划分的样本数。两个请求比例都必须严格位于 0 和 1
    之间且之和小于 1。默认各 0.1，余下约 0.8 分给训练集。
    空数据集返回 ``(0, 0, 0)``；1 或 2 条样本无法形成三个非空子集，抛
    ``ValueError``。
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, int):
        raise TypeError("n_samples must be an int")
    if n_samples < 0:
        raise ValueError("n_samples must be non-negative")
    validation = _validate_ratio(validation_ratio, "validation_ratio")
    test = _validate_ratio(test_ratio, "test_ratio")
    if validation + test >= 1.0:
        raise ValueError("validation_ratio + test_ratio must be less than 1")
    if n_samples == 0:
        return 0, 0, 0
    if n_samples < 3:
        raise ValueError(
            "at least three unique samples are required for non-empty train/validation/test splits"
        )

    n_validation, n_test = _clamp_counts(n_samples, validation, test)
    n_train = n_samples - n_validation - n_test
    return n_train, n_validation, n_test


def split_dataset(
    samples: Iterable[T],
    *,
    seed: int = DEFAULT_SEED,
    validation_ratio: float = DEFAULT_VALIDATION_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    deduplicate: bool = True,
    key: Callable[[T], object] | None = None,
    label: Callable[[T], object] | None = None,
    conflict_policy: str = "drop",
) -> DatasetSplit[T]:
    """先去重，再按随机种子划分训练集、验证集和测试集。

    参数
    ----
    samples:
        任意可迭代数据集，例如列表、生成器或去除空白后的归一化样本。
        单个字符串或字节串会被拒绝。输入对象不会被原地修改。
    seed:
        整数随机种子，默认 42；返回在 ``result.seed`` 中。每次使用独立的
        ``random.Random(seed)``，不影响全局随机状态。
    validation_ratio:
        请求的验证集比例，默认 0.1；实际数量与比例见返回值及统计字段。
    test_ratio:
        请求的测试集比例，默认 0.1；训练集占剩余部分。
    deduplicate:
        默认 ``True``，先执行去重。设为 ``False`` 可保留所有进入划分的样本，
        此时统计中的 ``enabled=False``、``unique_count=input_count``。
    key:
        去重 key 函数；省略时按样本自身判断重复。通用对象直接划分时可按需
        传入，例如 ``key=str.lower``。
    label:
        标签函数，用于检测同一 key 的不同标签。流水线传入
        ``lambda sample: sample.is_normal``。
    conflict_policy:
        ``"drop"`` 默认，整组丢弃标签冲突；``"first"`` 保留首次出现的样本。

    返回
    ----
    DatasetSplit
        含 ``train``、``validation``、``test`` 三个列表，以及实际使用的
        ``seed``、请求比例和 :class:`DeduplicationStats`。三个列表按种子
        洗牌后的顺序排列，保留的是去重时的原始对象。

    未传 ``key``/``label`` 的通用数据只按元素相等去重，不知道标签冲突；
    对 ``NormalizedSample`` 应传 ``key=lambda s: s.text`` 和
    ``label=lambda s: s.is_normal``，或直接使用 ``prepare_splits()``。
    """
    seed = _validate_seed(seed)
    validation = _validate_ratio(validation_ratio, "validation_ratio")
    test = _validate_ratio(test_ratio, "test_ratio")
    if validation + test >= 1.0:
        raise ValueError("validation_ratio + test_ratio must be less than 1")
    if not isinstance(deduplicate, bool):
        raise TypeError("deduplicate must be a bool")
    policy = _validate_conflict_policy(conflict_policy)
    if key is not None and not callable(key):
        raise TypeError("key must be callable or None")
    if label is not None and not callable(label):
        raise TypeError("label must be callable or None")

    if deduplicate:
        filtered = deduplicate_samples(
            samples, key=key, label=label, conflict_policy=policy
        )
        items = filtered.samples
        dedup_stats = filtered.statistics
    else:
        items = _materialize(samples)
        dedup_stats = DeduplicationStats(
            enabled=False,
            input_count=len(items),
            unique_count=len(items),
            duplicate_count=0,
            conflicting_group_count=0,
            conflict_dropped_count=0,
            retained_count=len(items),
        )

    n_train, n_validation, n_test = compute_split_counts(
        len(items), validation, test
    )
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    train_end = n_train
    validation_end = train_end + n_validation
    return DatasetSplit(
        train=[items[index] for index in order[:train_end]],
        validation=[items[index] for index in order[train_end:validation_end]],
        test=[items[index] for index in order[validation_end:validation_end + n_test]],
        seed=seed,
        validation_ratio=validation,
        test_ratio=test,
        deduplication=dedup_stats,
    )
