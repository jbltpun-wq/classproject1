#!/usr/bin/env python3
"""依次完成归一化、精确去重、随机种子划分和文件输出。

内存组合（不写文件）::

    prepared = prepare_splits(raw_samples, seed=42)

文件组合（命令行默认使用）::

    python functions/splitting/pipeline.py --seed 42
    python functions/splitting/pipeline.py --validation-ratio 0.1 --test-ratio 0.1
    python functions/splitting/pipeline.py --conflict-policy first

默认对每个语言分别执行：

1. 每一条 ``label<TAB>text`` 交给 ``process_samples()``，调用原有的
   ``normalize()`` 并累计归一化统计；
2. 按归一化后的 ``text`` 精确去重，默认整组丢弃同文不同标签的冲突样本；
3. 用记录的随机种子洗牌，依次切出训练集、验证集和测试集（默认约 8:1:1）；
4. 在 ``output/train``、``output/validation``、``output/test`` 各写一个 CSV。

输入语料只读。去重计数、三份数据的统计和哈希都写入 manifest，并渲染成中文报告。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

__all__ = [
    "PreparedDataset",
    "prepare_splits",
    "process_dataset_file",
    "summarize_samples",
    "render_split_report",
    "main",
]

SCRIPT_DIR = Path(__file__).resolve().parent
# splitting -> functions -> spamclassifier
PROJECT_ROOT = SCRIPT_DIR.parents[1]
# 让同级的统计模块可导入；统计模块内部会导入归一化模块。
_STATISTICS_DIR = SCRIPT_DIR.parent / "statistics"
if str(_STATISTICS_DIR) not in sys.path:
    sys.path.insert(0, str(_STATISTICS_DIR))

from processdatasets import read_labeled_lines, write_normalized_csv  # noqa: E402
from split import (  # noqa: E402
    DEFAULT_SEED,
    DEFAULT_TEST_RATIO,
    DEFAULT_VALIDATION_RATIO,
    CONFLICT_POLICIES,
    DatasetSplit,
    DeduplicationStats,
    split_dataset,
)
from stats import (  # noqa: E402
    DatasetStatistics,
    NormalizedSample,
    SampleFormatError,
    process_samples,
)

DEFAULT_ZH = PROJECT_ROOT / "datasets" / "chinese.txt"
DEFAULT_EN = PROJECT_ROOT / "datasets" / "english.txt"
DEFAULT_OUT_DIR = PROJECT_ROOT / "output"

DATASET_NAMES = {"zh": "中文", "en": "英文"}
PARTS = ("train", "validation", "test")
PART_NAMES = {"train": "训练集", "validation": "验证集", "test": "测试集"}
STAT_KEYS = ("samples", "normal_samples", "spam_samples", "empty_samples")


@dataclass(frozen=True, slots=True)
class PreparedDataset:
    """归一化并按种子去重划分后的内存结果。

    ``train``、``validation``、``test`` 是三个互不重叠的样本列表；
    ``statistics`` 是去重之前的归一化统计；``deduplication`` 记录去重和
    标签冲突的处理计数。``seed`` 与两个请求比例来自划分函数。
    """

    train: list[NormalizedSample]
    validation: list[NormalizedSample]
    test: list[NormalizedSample]
    seed: int
    validation_ratio: float
    test_ratio: float
    statistics: dict[str, int | float | None]
    deduplication: DeduplicationStats


def prepare_splits(
    raw_samples: Iterable[str],
    *,
    seed: int = DEFAULT_SEED,
    validation_ratio: float = DEFAULT_VALIDATION_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    drop_empty: bool = False,
    deduplicate: bool = True,
    conflict_policy: str = "drop",
) -> PreparedDataset:
    """把原始样本依次归一化、统计、按文本去重并按种子划分。

    参数
    ----
    raw_samples:
        原始文本可迭代对象，每条形如 ``"label<TAB>text"``。
    seed:
        整数随机种子，默认 42，原样记录在返回值中。
    validation_ratio:
        请求的验证集比例，默认 0.1。
    test_ratio:
        请求的测试集比例，默认 0.1。
    drop_empty:
        是否先丢弃归一化后为空的样本，默认保留。
    deduplicate:
        是否按归一化文本精确去重，默认 True。
    conflict_policy:
        ``"drop"`` 默认整组丢弃同文异标签；``"first"`` 只保留首次出现样本。

    返回
    ----
    PreparedDataset
        含训练、验证、测试三个列表，归一化统计和去重统计。

    去重 key 是 ``NormalizedSample.text``，标签是 ``is_normal``。非冲突的重复
    副本只保留最先出现的第一条，不会把不同标签合并为一个样本。
    """
    normalized, statistics = process_samples(raw_samples, drop_empty=drop_empty)
    split: DatasetSplit[NormalizedSample] = split_dataset(
        normalized,
        seed=seed,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        deduplicate=deduplicate,
        key=lambda sample: sample.text,
        label=lambda sample: sample.is_normal,
        conflict_policy=conflict_policy,
    )
    return PreparedDataset(
        train=split.train,
        validation=split.validation,
        test=split.test,
        seed=split.seed,
        validation_ratio=split.validation_ratio,
        test_ratio=split.test_ratio,
        statistics=statistics,
        deduplication=split.deduplication,
    )


def summarize_samples(samples: Iterable[NormalizedSample]) -> dict[str, int]:
    """返回一批样本的总数、正常数、垃圾数、空文本数。"""
    sample_list = list(samples)
    samples_n = len(sample_list)
    normal = sum(1 for sample in sample_list if sample.is_normal)
    empty = sum(1 for sample in sample_list if sample.text == "")
    return {
        "samples": samples_n,
        "normal_samples": normal,
        "spam_samples": samples_n - normal,
        "empty_samples": empty,
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative_path(path: Path) -> str:
    """返回相对包根目录的 POSIX 路径；包外的自定义输入只记录文件名。"""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def _overlap_audit(split: DatasetSplit[NormalizedSample]) -> dict[str, int]:
    """统计任意两份划分共享了多少种归一化文本（正常情况下应为 0）。"""
    train_texts = {sample.text for sample in split.train}
    validation_texts = {sample.text for sample in split.validation}
    test_texts = {sample.text for sample in split.test}
    return {
        "train_validation_shared_texts": len(train_texts & validation_texts),
        "train_test_shared_texts": len(train_texts & test_texts),
        "validation_test_shared_texts": len(validation_texts & test_texts),
    }


def _write_part(path: Path, samples: list[NormalizedSample]) -> dict:
    """写出一个子集，并返回路径、哈希和该子集的统计。"""
    write_normalized_csv(path, samples)
    return {
        "file": path.name,
        "path": _relative_path(path),
        "sha256": _sha256_file(path),
        "statistics": summarize_samples(samples),
    }


def process_dataset_file(
    input_path: Path | str,
    output_dir: Path | str,
    *,
    stem: str,
    seed: int = DEFAULT_SEED,
    validation_ratio: float = DEFAULT_VALIDATION_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    drop_empty: bool = False,
    deduplicate: bool = True,
    conflict_policy: str = "drop",
) -> dict:
    """处理一个原始语料文件，写出三份 CSV，并返回该数据集的 manifest 条目。

    会在 ``output_dir/train/<stem>.csv``、``output_dir/validation/<stem>.csv``、
    ``output_dir/test/<stem>.csv`` 写文件。原始文件只读且不修改。归一化统计
    对应去重前的全部有效样本；``deduplication`` 给出删除重复和冲突的计数；
    ``retained_samples`` 是最终实际写入三份文件的总数。每个子集的路径都存储为
    相对包根目录的 POSIX 路径。
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    lines, source_sha = read_labeled_lines(input_path)
    accumulator = DatasetStatistics(drop_empty=drop_empty)
    normalized: list[NormalizedSample] = []

    for line_number, raw_sample in enumerate(lines, start=1):
        try:
            sample = accumulator.add_sample(raw_sample)
        except SampleFormatError as exc:
            raise SampleFormatError(
                f"{input_path.name}: line {line_number}: {exc}"
            ) from exc
        if sample is not None:
            normalized.append(sample)

    split: DatasetSplit[NormalizedSample] = split_dataset(
        normalized,
        seed=seed,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        deduplicate=deduplicate,
        key=lambda sample: sample.text,
        label=lambda sample: sample.is_normal,
        conflict_policy=conflict_policy,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = {}
    for part in PARTS:
        part_path = output_dir / part / f"{stem}.csv"
        entries[part] = _write_part(part_path, getattr(split, part))

    total = len(normalized)
    retained = len(split.train) + len(split.validation) + len(split.test)

    def _ratio(count: int) -> float | None:
        return round(count / retained, 6) if retained else None

    return {
        "source_file": input_path.name,
        "source_path": _relative_path(input_path),
        "source_sha256": source_sha,
        "seed": split.seed,
        "requested_validation_ratio": split.validation_ratio,
        "requested_test_ratio": split.test_ratio,
        "normalized_samples": total,
        "retained_samples": retained,
        "actual_train_ratio": _ratio(len(split.train)),
        "actual_validation_ratio": _ratio(len(split.validation)),
        "actual_test_ratio": _ratio(len(split.test)),
        "normalization_statistics": accumulator.summary(),
        "deduplication": asdict(split.deduplication),
        "train": entries["train"],
        "validation": entries["validation"],
        "test": entries["test"],
        "overlap_audit": _overlap_audit(split),
    }


def _sum_part_statistics(datasets: dict[str, dict], part: str) -> dict[str, int]:
    """将一个子集在中文、英文数据集上的计数逐项相加。"""
    return {
        key: sum(
            dataset[part]["statistics"][key] for dataset in datasets.values()
        )
        for key in STAT_KEYS
    }


def _build_manifest(
    datasets: dict[str, dict],
    *,
    seed: int,
    validation_ratio: float,
    test_ratio: float,
    drop_empty: bool,
    deduplicate: bool,
    conflict_policy: str,
) -> dict:
    """汇总每个数据集的条目，生成可追溯的划分清单。"""
    part_totals = {
        part: _sum_part_statistics(datasets, part) for part in PARTS
    }
    all_total = {
        key: sum(part_totals[part][key] for part in PARTS) for key in STAT_KEYS
    }
    n_total = all_total["samples"]
    n_normalized = sum(dataset["normalized_samples"] for dataset in datasets.values())
    total = {
        "train": part_totals["train"],
        "validation": part_totals["validation"],
        "test": part_totals["test"],
        "all": all_total,
        "normalized_samples": n_normalized,
        "retained_samples": n_total,
        "removed_samples": n_normalized - n_total,
        "actual_train_ratio": round(n_total and part_totals["train"]["samples"] / n_total, 8) or None,
        "actual_validation_ratio": round(n_total and part_totals["validation"]["samples"] / n_total, 8) or None,
        "actual_test_ratio": round(n_total and part_totals["test"]["samples"] / n_total, 8) or None,
    }
    return {
        "description": (
            "对归一化短信数据集执行同文异标签冲突处理、精确去重和带种子的"
            "训练/验证/测试随机划分。归一化来自 functions/normalization/normalize.py，"
            "统计来自 functions/statistics/stats.py，划分来自 "
            "functions/splitting/split.py；中英文数据集分别独立划分。"
        ),
        "paths_relative_to": "spamclassifier root",
        "algorithm": (
            "先按归一化后的 text 分组：默认 drop 整组丢弃同文异标签的冲突组，"
            "或 first 保留首次出现的样本；非冲突组只留首条。记去重后数量为 n，"
            "n_validation=max(1,floor(n*validation_ratio+0.5))，"
            "n_test=max(1,floor(n*test_ratio+0.5))，若两者之和超过 n-1 则"
            "从超出请求配额较多的那份开始减少；剩余为 n_train。"
            "最后 order=list(range(n)); random.Random(seed).shuffle(order)，"
            "按训练集、验证集、测试集的顺序依次切片。"
        ),
        "options": {
            "seed": seed,
            "validation_ratio": validation_ratio,
            "test_ratio": test_ratio,
            "drop_empty": drop_empty,
            "deduplicate": deduplicate,
            "conflict_policy": conflict_policy if deduplicate else "not_applied",
            "split_scope": "each dataset independently",
            "stratified": False,
            "deduplication_key": "normalized text (exact match)",
            "python_version": platform.python_version(),
        },
        "csv_format": {
            "encoding": "utf-8-sig (UTF-8 with BOM)",
            "line_endings": "LF",
            "columns": ["is_normal", "text"],
            "label_semantics": {
                "1": "normal / ham",
                "0": "spam",
            },
        },
        "datasets": datasets,
        "total": total,
    }


def _percent(part: int, total: int) -> str:
    return f"{part / total * 100:.4f}%" if total else "—"


def render_split_report(manifest: dict) -> str:
    """把 manifest 渲染成中文 Markdown 报告。"""
    options = manifest["options"]
    datasets = manifest["datasets"]
    total = manifest["total"]
    all_n = total["all"]["samples"]
    dedup_enabled = options["deduplicate"]
    policy = options["conflict_policy"]
    if not dedup_enabled:
        dedup_sentence = "未启用去重（保留所有进入划分的样本，不作标签冲突处理）。"
    elif policy == "drop":
        dedup_sentence = (
            "已启用按归一化文本精确去重的模式，冲突策略为 `drop`：同一文本出现"
            "不同标签时整组丢弃，其余重复文本仅保留首次出现的一条（保留它的原标签）。"
        )
    else:
        dedup_sentence = (
            "已启用按归一化文本精确去重的模式，冲突策略为 `first`：重复文本只保留"
            "首次出现的一条，即使后续副本标签不同也不替换。"
        )
    lines = [
        "# 归一化数据集去重与划分报告",
        "",
        "本报告由 `functions/splitting/pipeline.py` 生成。流水线：原始 `label<TAB>text` → "
        "`normalize()` 归一化 → `functions/statistics/stats.py` 累计统计 → "
        "`split_dataset()` 处理标签冲突、去重并按种子洗牌 → 写出训练集、验证集、测试集 CSV。",
        "",
        "## 划分设置",
        "",
        f"- **随机种子：`{options['seed']}`**；已写入 `splitmanifest.json` 的 "
        "`options.seed` 和每个数据集条目的 `seed`。相同输入与选项可复现三份划分。",
        f"- **请求验证集比例：`{options['validation_ratio']}`；请求测试集比例："
        f"`{options['test_ratio']}`**。训练集占剩余比例，默认约为 8 : 1 : 1；"
        "实际占比按下方整数样本数计算。",
        f"- **去重策略：** {dedup_sentence}",
        "- **去重范围：** 每个语言的数据集各自独立按归一化 `text` 精确匹配，"
        "不跨语言合并，不做近重复检测或语义去重。",
        "- 划分对象：中文、英文数据集分别独立划分；两个数据集使用同一个种子，"
        "但不会先混合再划分。",
        "- 标签：`is_normal=1` 表示正常短信（原中文标签 0 或英文 ham）；"
        "`is_normal=0` 表示垃圾短信（原中文标签 1 或英文 spam）。",
        "- 随机算法：`order = list(range(n)); random.Random(seed).shuffle(order)`，"
        "按训练集、验证集、测试集的顺序依次切片；不依赖全局随机状态。",
        "- 数量算法：验证集、测试集分别按 `max(1, floor(n * ratio + 0.5))` 计算，"
        "其中 n 是去重后样本数；若两者之和超过 `n - 1`，则从超出请求配额较多的"
        "那份开始减少，保证三份都非空、训练集至少一条。",
        "- 普通随机划分：**未按标签分层**。"
        + ("空归一化文本已在归一化统计阶段过滤，不参与划分。" if options["drop_empty"] else "保留空归一化文本；空文本也参与去重。"),
    ]
    if options.get("python_version"):
        lines.append(
            f"- 划分时 Python 版本：`{options['python_version']}`"
            "（洗牌结果依赖该版本的标准库实现）。"
        )
    lines += [
        "",
        "## 去重结果",
        "",
        "“去重前”是归一化后、去重前的行数；“多余重复行”等于去重前行数减唯一文本种数；"
        "“整组丢弃冲突组”统计的是被丢弃的文本种数，不是原始行数。"
        "最终保留数等于唯一文本种数减整组丢弃冲突组数。",
        "",
        "| 数据集 | 去重前 | 唯一文本种数 | 多余重复行 | 含标签冲突的文本种数 | 整组丢弃冲突组 | 最终保留 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, dataset in datasets.items():
        dedup = dataset["deduplication"]
        lines.append(
            f"| {DATASET_NAMES.get(key, key)} | {dedup['input_count']} "
            f"| {dedup['unique_count']} | {dedup['duplicate_count']} "
            f"| {dedup['conflicting_group_count']} "
            f"| {dedup['conflict_dropped_count']} | {dedup['retained_count']} |"
        )
    removed = total["removed_samples"]
    lines += [
        "",
        f"合计：归一化后 {total['normalized_samples']} 条，去重后保留 {total['retained_samples']} 条，"
        f"共移除 {removed} 条（包含多余的重复行与整组丢弃的冲突样本）。"
        "下表各子集占本数据集保留样本的比例，分母是最终参与划分的条数。",
        "",
        "## 划分结果",
        "",
        "| 数据集 | 子集 | CSV 文件 | 样本数 | 占本数据集保留样本 | 正常（is_normal=1） | 垃圾（is_normal=0） | 空文本 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for key, dataset in datasets.items():
        dataset_name = DATASET_NAMES.get(key, key)
        dataset_total = dataset["retained_samples"]
        for part in PARTS:
            stats = dataset[part]["statistics"]
            lines.append(
                f"| {dataset_name} | {PART_NAMES[part]} | `{dataset[part]['path']}` "
                f"| {stats['samples']} | {_percent(stats['samples'], dataset_total)} "
                f"| {stats['normal_samples']} | {stats['spam_samples']} "
                f"| {stats['empty_samples']} |"
            )
    for part in PARTS:
        stats = total[part]
        lines.append(
            f"| **合计** | {PART_NAMES[part]} | — | {stats['samples']} "
            f"| {_percent(stats['samples'], all_n)} | {stats['normal_samples']} "
            f"| {stats['spam_samples']} | {stats['empty_samples']} |"
        )
    n_train = total["train"]["samples"]
    n_validation = total["validation"]["samples"]
    n_test = total["test"]["samples"]
    lines += [
        "",
        f"合计最终保留 {all_n} 条：训练集 {n_train} 条、验证集 {n_validation} 条、"
        f"测试集 {n_test} 条；三份实际占比分别为 {_percent(n_train, all_n)}、"
        f"{_percent(n_validation, all_n)}、{_percent(n_test, all_n)}。",
        "每个样本只属于一个子集，数量按整数计数并四舍五入，实际占比可能与请求"
        "比例有很小的差异。",
        "",
        "## 集合间文本重叠审计",
        "",
        "下表统计任意两份划分共享的归一化文本种数（包含空文本）；默认去重启用时"
        "三个数都应为 0。",
        "",
        "| 数据集 | 训练集∩验证集 | 训练集∩测试集 | 验证集∩测试集 |",
        "|---|---:|---:|---:|",
    ]
    for key, dataset in datasets.items():
        audit = dataset["overlap_audit"]
        lines.append(
            f"| {DATASET_NAMES.get(key, key)} | {audit['train_validation_shared_texts']} "
            f"| {audit['train_test_shared_texts']} | {audit['validation_test_shared_texts']} |"
        )
    lines += [
        "",
        "## 产物与复现",
        "",
        "- `output/train/chinese.csv`、`output/validation/chinese.csv`、"
        "`output/test/chinese.csv`；英文对应 `chinese` 换为 `english`，共六份 CSV。",
        "- `functions/splitting/splitmanifest.json`：完整随机种子、比例、去重选项和计数、"
        "每份 CSV 的 SHA-256、原始语料 SHA-256、归一化统计、标签计数及集合重叠审计。",
        "- `functions/splitting/pipeline.py`：`prepare_splits()`（内存组合）、"
        "`process_dataset_file()`（单文件组合）、`main()`（命令行启动）；"
        "`functions/splitting/split.py`：通用 `deduplicate_samples()`、"
        "`compute_split_counts()`、`split_dataset()`；`functions/splitting/testsplit.py`：单元测试。",
        "",
        "复现默认流程（在总文件夹 `spamclassifier` 下）："
        "`python functions/splitting/pipeline.py --seed "
        f"{options['seed']} --validation-ratio {options['validation_ratio']} "
        f"--test-ratio {options['test_ratio']}`。",
        "",
    ]
    return "\n".join(lines)


def _write_text_lf(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def main(argv: list[str] | None = None) -> int:
    """命令行启动：默认处理中英文语料，写出三份划分、manifest 和报告。"""
    parser = argparse.ArgumentParser(
        description=(
            "归一化带标签的短信语料，按归一化文本精确去重并处理标签冲突，"
            "再按随机种子划分训练集、验证集和测试集（默认约 8:1:1，seed=42）。"
        )
    )
    parser.add_argument("--zh", type=Path, default=DEFAULT_ZH, help="中文原始语料路径")
    parser.add_argument("--en", type=Path, default=DEFAULT_EN, help="英文原始语料路径")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="三份 CSV 的上级输出目录")
    parser.add_argument("--report-dir", type=Path, default=SCRIPT_DIR, help="manifest 和报告的保存目录")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="整数随机种子，默认 42")
    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=DEFAULT_VALIDATION_RATIO,
        help="请求的验证集比例，默认 0.1",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=DEFAULT_TEST_RATIO,
        help="请求的测试集比例，默认 0.1",
    )
    parser.add_argument(
        "--drop-empty",
        action="store_true",
        help="在归一化后过滤空文本（默认保留）；与去重不是同一步骤",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="关闭去重（默认启用精确去重和冲突处理）",
    )
    parser.add_argument(
        "--conflict-policy",
        choices=CONFLICT_POLICIES,
        default="drop",
        help="同文异标签时 drop 整组丢弃（默认）或 first 只留首次出现样本",
    )
    args = parser.parse_args(argv)

    deduplicate = not args.keep_duplicates
    try:
        datasets = {}
        for key, input_path, stem in (
            ("zh", args.zh, "chinese"),
            ("en", args.en, "english"),
        ):
            datasets[key] = process_dataset_file(
                input_path,
                args.out_dir,
                stem=stem,
                seed=args.seed,
                validation_ratio=args.validation_ratio,
                test_ratio=args.test_ratio,
                drop_empty=args.drop_empty,
                deduplicate=deduplicate,
                conflict_policy=args.conflict_policy,
            )
        manifest = _build_manifest(
            datasets,
            seed=args.seed,
            validation_ratio=args.validation_ratio,
            test_ratio=args.test_ratio,
            drop_empty=args.drop_empty,
            deduplicate=deduplicate,
            conflict_policy=args.conflict_policy,
        )
    except (SampleFormatError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    args.report_dir.mkdir(parents=True, exist_ok=True)
    _write_text_lf(
        args.report_dir / "splitmanifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )
    _write_text_lf(
        args.report_dir / "splitreport.md", render_split_report(manifest)
    )

    print(
        f"seed={manifest['options']['seed']} "
        f"validation_ratio={manifest['options']['validation_ratio']} "
        f"test_ratio={manifest['options']['test_ratio']} "
        f"deduplicate={manifest['options']['deduplicate']} "
        f"conflict_policy={manifest['options']['conflict_policy']}"
    )
    for key, dataset in manifest["datasets"].items():
        dedup = dataset["deduplication"]
        counts = " ".join(
            f"{part}={dataset[part]['statistics']['samples']}" for part in PARTS
        )
        print(
            f"[{key}] normalized={dataset['normalized_samples']} "
            f"unique={dedup['unique_count']} conflicts_dropped={dedup['conflict_dropped_count']} "
            f"retained={dataset['retained_samples']} {counts}"
        )
    print(f"outputs: {_relative_path(args.out_dir)}")
    print(f"manifest: {_relative_path(args.report_dir / 'splitmanifest.json')}")
    print(f"report: {_relative_path(args.report_dir / 'splitreport.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
