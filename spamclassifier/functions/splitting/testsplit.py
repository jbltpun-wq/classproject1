"""去重、随机种子划分和组合流水线的单元测试与文件级测试。

在 ``spamclassifier`` 目录下运行：
    python -X utf8 -m unittest discover -s functions/splitting -p "test*.py" -v

测试只依赖标准库。临时文件写在当前函数的 ``testtmp`` 子目录内，结束后删除。
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import shutil
import unittest
import uuid
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict
from pathlib import Path

from pipeline import (
    DEFAULT_EN,
    DEFAULT_OUT_DIR,
    DEFAULT_ZH,
    PROJECT_ROOT,
    PreparedDataset,
    main,
    prepare_splits,
    process_dataset_file,
    render_split_report,
    summarize_samples,
)
from processdatasets import read_labeled_lines
from split import (
    DEFAULT_SEED,
    DEFAULT_TEST_RATIO,
    DEFAULT_VALIDATION_RATIO,
    DatasetSplit,
    DeduplicationStats,
    compute_split_counts,
    deduplicate_samples,
    split_dataset,
)
from stats import NormalizedSample, SampleFormatError, process_samples

TEST_TMP_ROOT = Path(__file__).resolve().parent / "testtmp"


@contextmanager
def workspace_temp_dir():
    """创建一个测试临时目录，并在退出时递归清理它。"""
    TEST_TMP_ROOT.mkdir(exist_ok=True)
    directory = TEST_TMP_ROOT / f"case{uuid.uuid4().hex}"
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)
        try:
            TEST_TMP_ROOT.rmdir()  # 只在目录为空时删除；其他并发测试可能还在使用。
        except OSError:
            pass


def synthetic_raw_samples(n: int, prefix: str = "message") -> list[str]:
    """生成 n 条互不相同的原始带标签样本，混有正常和垃圾标签。"""
    return [
        f"{'1' if i % 4 == 0 else '0'}\t{prefix} number {i}"
        for i in range(n)
    ]


def raw_with_duplicates_and_conflict(
    n: int = 40, prefix: str = "zh"
) -> tuple[list[str], list[str]]:
    """返回 n 条唯一原始样本，再附加重复行和一个同文异标签冲突组。

    末尾共追加三条：第一条样本的两个同标签副本，以及第三条样本的一个
    相反标签副本。返回的第二个值是这三条原始样本对应的归一化文本，避免
    在测试里手写归一化的预期结果。
    """
    raw = synthetic_raw_samples(n, prefix=prefix)
    first_three = [process_samples([line])[0][0].text for line in raw[:3]]
    raw.extend(
        [
            f"1\t{first_three[0]}",  # 与原始第 1 条同为垃圾标签，是普通重复。
            f"1\t{first_three[0]}",
            f"1\t{first_three[2]}",  # 原始第 3 条是正常标签，这里制造标签冲突。
        ]
    )
    return raw, first_three


def read_normalized_csv(path: Path) -> list[tuple[int, str]]:
    """读取 pipeline 写出的 CSV，并检查表头与列数。"""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows or rows[0] != ["is_normal", "text"]:
        raise AssertionError(f"unexpected CSV header in {path.name}: {rows[:1]!r}")
    if any(len(row) != 2 for row in rows[1:]):
        raise AssertionError(f"a row does not have two columns in {path.name}")
    return [(int(label), text) for label, text in rows[1:]]


def rows_of(samples: list[NormalizedSample]) -> list[tuple[int, str]]:
    """把内存样本改成与 CSV 单元格相同的（标签、文本）表示。"""
    return [(1 if sample.is_normal else 0, sample.text) for sample in samples]


class ComputeSplitCountsTests(unittest.TestCase):
    """验证三个子集的数量、四舍五入和比例边界。"""

    def test_default_constants_and_normal_sizes(self):
        """默认比例是验证、测试各 0.1，种子为 42。"""
        self.assertEqual(DEFAULT_TEST_RATIO, 0.1)
        self.assertEqual(DEFAULT_VALIDATION_RATIO, 0.1)
        self.assertEqual(DEFAULT_SEED, 42)
        self.assertEqual(compute_split_counts(100), (80, 10, 10))
        self.assertEqual(compute_split_counts(100, 0.1, 0.1), (80, 10, 10))
        self.assertEqual(compute_split_counts(7763), (6211, 776, 776))
        self.assertEqual(compute_split_counts(5159), (4127, 516, 516))

    def test_half_values_round_up_and_train_gets_the_remainder(self):
        """0.5 向上取整而非银行家舍入，训练数是总数减去另两份。"""
        for n, expected in [(15, (11, 2, 2)), (14, (12, 1, 1)), (100, (80, 10, 10))]:
            with self.subTest(n=n):
                self.assertEqual(compute_split_counts(n), expected)
        for validation, test, expected in [
            (0.2, 0.3, (50, 20, 30)),
            (0.25, 0.25, (50, 25, 25)),
        ]:
            with self.subTest(validation=validation, test=test):
                self.assertEqual(compute_split_counts(100, validation, test), expected)

    def test_small_and_extreme_cases_keep_three_splits_nonempty(self):
        """极小数据集或很大的请求比例也只缩减到三份都至少一条。"""
        self.assertEqual(compute_split_counts(0), (0, 0, 0))
        cases = [
            (3, 0.1, 0.1, (1, 1, 1)),
            (4, 0.1, 0.1, (2, 1, 1)),
            (5, 0.49, 0.49, (1, 2, 2)),
            (3, 0.49, 0.49, (1, 1, 1)),
            (10, 0.45, 0.45, (1, 4, 5)),
            (10, 0.01, 0.98, (1, 1, 8)),
        ]
        for n, validation, test, expected in cases:
            with self.subTest(n=n, validation=validation, test=test):
                result = compute_split_counts(n, validation, test)
                self.assertEqual(result, expected)
                self.assertTrue(all(count >= 1 for count in result))
                self.assertEqual(sum(result), n)

    def test_count_must_be_a_nonnegative_integer_and_at_least_three(self):
        """非整数参数被拒绝；1、2 条样本不能划分成三份非空数据。"""
        for n in (1, 2):
            with self.subTest(n=n):
                with self.assertRaisesRegex(ValueError, "at least three unique samples"):
                    compute_split_counts(n)
        for bad in (True, False, 1.5, "10", None):
            with self.subTest(n=bad):
                with self.assertRaises(TypeError):
                    compute_split_counts(bad)  # type: ignore[arg-type]
        for bad in (-1, -10):
            with self.subTest(n=bad):
                with self.assertRaises(ValueError):
                    compute_split_counts(bad)

    def test_invalid_ratios_are_rejected(self):
        """比例必须为有限实数、严格在 (0,1) 内且两者之和小于 1。"""
        for bad in (0.0, 1.0, -0.1, 1.1, float("nan"), float("inf"), float("-inf")):
            with self.subTest(ratio=bad):
                with self.assertRaises(ValueError):
                    compute_split_counts(10, validation_ratio=bad)
                with self.assertRaises(ValueError):
                    compute_split_counts(10, test_ratio=bad)
        for bad in (None, "0.1", True, False):
            with self.subTest(ratio=bad):
                with self.assertRaises(TypeError):
                    compute_split_counts(10, validation_ratio=bad)  # type: ignore[arg-type]
        for validation, test in ((0.5, 0.5), (0.6, 0.5), (0.9, 0.2)):
            with self.subTest(validation=validation, test=test):
                with self.assertRaisesRegex(ValueError, "must be less than 1"):
                    compute_split_counts(10, validation, test)


class DeduplicateSamplesTests(unittest.TestCase):
    """验证通用去重函数、标签冲突策略和统计关系。"""

    def test_exact_duplicate_rows_keep_first_occurrence_and_order(self):
        """普通重复保留第一次出现的项和原顺序，计数吻合。"""
        samples = ["b", "a", "b", "c", "a"]
        before = list(samples)
        result = deduplicate_samples(samples)
        self.assertEqual(result.samples, ["b", "a", "c"])
        self.assertEqual(
            result.statistics,
            DeduplicationStats(
                enabled=True,
                input_count=5,
                unique_count=3,
                duplicate_count=2,
                conflicting_group_count=0,
                conflict_dropped_count=0,
                retained_count=3,
            ),
        )
        self.assertEqual(samples, before)  # 不原地修改输入列表。

    def test_custom_key_can_ignore_case_and_other_fields(self):
        """key 相同就视为重复；没有 label 时不检测标签冲突。"""
        samples = [
            ("Hello", "first"),
            ("HELLO", "second"),
            ("world", "third"),
            ("World", "fourth"),
        ]
        result = deduplicate_samples(samples, key=lambda item: item[0].lower())
        self.assertEqual(result.samples, [("Hello", "first"), ("world", "third")])
        self.assertEqual(result.statistics.input_count, 4)
        self.assertEqual(result.statistics.unique_count, 2)
        self.assertEqual(result.statistics.duplicate_count, 2)
        self.assertEqual(result.statistics.conflicting_group_count, 0)
        self.assertEqual(result.statistics.retained_count, 2)

    def test_conflicting_labels_drop_the_whole_group_by_default(self):
        """同一 key 有不同标签时，drop 策略连首次样本也不保留。"""
        samples = [("same", 0), ("other", 1), ("same", 1), ("same", 0)]
        result = deduplicate_samples(
            samples,
            key=lambda item: item[0],
            label=lambda item: item[1],
        )
        self.assertEqual(result.samples, [("other", 1)])
        self.assertEqual(result.statistics.input_count, 4)
        self.assertEqual(result.statistics.unique_count, 2)
        self.assertEqual(result.statistics.duplicate_count, 2)
        self.assertEqual(result.statistics.conflicting_group_count, 1)
        self.assertEqual(result.statistics.conflict_dropped_count, 1)
        self.assertEqual(result.statistics.retained_count, 1)
        # 删除数 = 多余重复行 + 被整组丢弃的冲突组种数（不是该组的原始行数）。
        self.assertEqual(
            result.statistics.input_count - result.statistics.retained_count,
            result.statistics.duplicate_count + result.statistics.conflict_dropped_count,
        )

    def test_first_policy_keeps_only_the_first_sample_of_a_conflict_group(self):
        """first 策略保留冲突组首次样本的标签和对象，不污染其他组。"""
        samples = [("same", 0), ("other", 1), ("same", 1), ("same", 0)]
        result = deduplicate_samples(
            samples,
            key=lambda item: item[0],
            label=lambda item: item[1],
            conflict_policy="first",
        )
        self.assertEqual(result.samples, [("same", 0), ("other", 1)])
        self.assertEqual(result.statistics.conflicting_group_count, 1)
        self.assertEqual(result.statistics.conflict_dropped_count, 0)
        self.assertEqual(result.statistics.retained_count, 2)
        self.assertEqual(result.statistics.duplicate_count, 2)

    def test_unhashable_keys_fall_back_to_equality_comparison(self):
        """列表等不可哈希的 key 也能正确分组和检测冲突。"""
        duplicates = deduplicate_samples([["a", 1], ["b", 1], ["a", 1]])
        self.assertEqual(duplicates.samples, [["a", 1], ["b", 1]])
        self.assertEqual(duplicates.statistics.unique_count, 2)
        self.assertEqual(duplicates.statistics.duplicate_count, 1)

        conflicting = deduplicate_samples(
            [(["same"], 0), (["same"], 1), (["other"], 0)],
            key=lambda item: item[0],
            label=lambda item: item[1],
        )
        self.assertEqual(conflicting.samples, [(["other"], 0)])
        self.assertEqual(conflicting.statistics.unique_count, 2)
        self.assertEqual(conflicting.statistics.conflicting_group_count, 1)
        self.assertEqual(conflicting.statistics.conflict_dropped_count, 1)
        self.assertEqual(conflicting.statistics.retained_count, 1)

    def test_empty_input_and_empty_retained_result(self):
        """空输入统计为零；所有组都冲突时允许去重结果为空。"""
        empty = deduplicate_samples([])
        self.assertEqual(empty.samples, [])
        self.assertEqual(
            empty.statistics,
            DeduplicationStats(True, 0, 0, 0, 0, 0, 0),
        )
        all_conflict = deduplicate_samples(
            [("x", 0), ("x", 1)],
            key=lambda item: item[0],
            label=lambda item: item[1],
        )
        self.assertEqual(all_conflict.samples, [])
        self.assertEqual(all_conflict.statistics.retained_count, 0)
        self.assertEqual(all_conflict.statistics.input_count, 2)
        self.assertEqual(all_conflict.statistics.unique_count, 1)
        self.assertEqual(all_conflict.statistics.duplicate_count, 1)
        self.assertEqual(all_conflict.statistics.conflict_dropped_count, 1)

    def test_invalid_options_and_single_string_are_rejected(self):
        """坏策略、非可调用回调以及误传单个字符串都要报错。"""
        with self.assertRaisesRegex(ValueError, "conflict_policy"):
            deduplicate_samples(["a", "b"], conflict_policy="last")
        with self.assertRaises(TypeError):
            deduplicate_samples(["a"], key=42)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            deduplicate_samples(["a"], label=42)  # type: ignore[arg-type]
        for bad in ("not a dataset", b"bytes", bytearray(b"bytes")):
            with self.subTest(kind=type(bad).__name__):
                with self.assertRaisesRegex(TypeError, "not a single str/bytes"):
                    deduplicate_samples(bad)  # type: ignore[arg-type]


class SplitDatasetTests(unittest.TestCase):
    """验证通用数据集的三份划分、种子、可复现性和边界行为。"""

    def test_default_partition_is_complete_disjoint_and_does_not_mutate_input(self):
        """默认约 8:1:1；三份并集等于去重后的原数据，输入列表不变。"""
        items = list(range(7763))
        result = split_dataset(items, seed=42)
        self.assertIsInstance(result, DatasetSplit)
        self.assertEqual(
            (len(result.train), len(result.validation), len(result.test)),
            (6211, 776, 776),
        )
        self.assertEqual(sum(len(getattr(result, part)) for part in ("train", "validation", "test")), len(items))
        self.assertEqual(
            Counter(result.train + result.validation + result.test), Counter(items)
        )
        self.assertTrue(set(result.train).isdisjoint(result.validation))
        self.assertTrue(set(result.train).isdisjoint(result.test))
        self.assertTrue(set(result.validation).isdisjoint(result.test))
        self.assertEqual(items, list(range(7763)))
        self.assertEqual((result.seed, result.validation_ratio, result.test_ratio), (42, 0.1, 0.1))
        self.assertEqual(result.deduplication.input_count, 7763)

    def test_actual_unique_corpus_sizes(self):
        """中文去重保留 7763 条、英文 5159 条时的实际划分数量。"""
        zh = split_dataset(range(7763))
        en = split_dataset(range(5159))
        self.assertEqual((len(zh.train), len(zh.validation), len(zh.test)), (6211, 776, 776))
        self.assertEqual((len(en.train), len(en.validation), len(en.test)), (4127, 516, 516))

    def test_same_seed_is_reproducible_and_different_seeds_change_partition(self):
        """相同输入和种子完全相同；不同种子会得到不同的洗牌结果。"""
        first = split_dataset(range(100), seed=2026, validation_ratio=0.1, test_ratio=0.2)
        second = split_dataset(list(range(100)), seed=2026, validation_ratio=0.1, test_ratio=0.2)
        self.assertEqual(first, second)
        self.assertEqual((len(first.train), len(first.validation), len(first.test)), (70, 10, 20))
        self.assertEqual((first.seed, first.test_ratio, first.validation_ratio), (2026, 0.2, 0.1))

        other = split_dataset(range(100), seed=2027, validation_ratio=0.1, test_ratio=0.2)
        self.assertNotEqual(first.train, other.train)
        self.assertNotEqual(set(first.test), set(other.test))
        self.assertEqual(other.seed, 2027)

    def test_order_is_the_seeded_shuffle_cut_in_three_parts(self):
        """输出顺序严格来自独立的 Random(seed).shuffle 后的连续三段。"""
        items = list(range(20))
        expected = list(range(20))
        random.Random(42).shuffle(expected)
        result = split_dataset(items, seed=42)
        self.assertEqual(result.train, expected[:16])
        self.assertEqual(result.validation, expected[16:18])
        self.assertEqual(result.test, expected[18:])
        self.assertNotEqual(result.train, list(range(16)))

    def test_does_not_read_or_change_global_random_state(self):
        """划分只使用局部随机数生成器，不扰动全局 random 状态。"""
        random.seed(2026)
        expected_next = [random.random() for _ in range(3)]
        random.seed(2026)
        split_dataset(range(50), seed=7)
        actual_next = [random.random() for _ in range(3)]
        self.assertEqual(actual_next, expected_next)

        random.seed(1)
        first = split_dataset(range(50), seed=7)
        random.seed(999)
        for _ in range(10):
            random.random()
        second = split_dataset(range(50), seed=7)
        self.assertEqual(first, second)

    def test_works_with_generator_and_preserves_arbitrary_object_identity(self):
        """生成器可用；任意可哈希对象既不被复制也不被替换。"""
        result = split_dataset((value * 10 for value in range(20)), seed=0, test_ratio=0.25)
        self.assertEqual((len(result.train), len(result.validation), len(result.test)), (13, 2, 5))
        self.assertEqual(result.seed, 0)
        self.assertEqual(
            Counter(result.train + result.validation + result.test), Counter(range(0, 200, 10))
        )

        objects = [object() for _ in range(12)]
        result = split_dataset(objects, seed=9, test_ratio=0.25)
        self.assertEqual((len(result.train), len(result.validation), len(result.test)), (8, 1, 3))
        self.assertCountEqual(
            [id(item) for item in result.train + result.validation + result.test],
            [id(item) for item in objects],
        )

    def test_default_deduplicates_equal_items_before_splitting(self):
        """默认先去重：重复项只留首条，再对剩余数据做划分。"""
        items = [1, 2, 1, 3, 4, 5, 6, 7, 8, 9, 10]
        result = split_dataset(items, seed=42)
        self.assertEqual(result.deduplication.enabled, True)
        self.assertEqual(result.deduplication.input_count, 11)
        self.assertEqual(result.deduplication.unique_count, 10)
        self.assertEqual(result.deduplication.duplicate_count, 1)
        self.assertEqual(result.deduplication.retained_count, 10)
        self.assertEqual((len(result.train), len(result.validation), len(result.test)), (8, 1, 1))
        combined = result.train + result.validation + result.test
        self.assertEqual(sorted(combined), list(range(1, 11)))
        self.assertEqual(combined.count(1), 1)

    def test_deduplicate_false_keeps_duplicates_and_reports_disabled(self):
        """关闭去重后保留重复行参与划分，统计明确显示 enabled=False。"""
        items = [1, 2, 1, 3, 4, 5, 6, 7, 8, 9, 10]
        result = split_dataset(items, seed=42, deduplicate=False)
        self.assertFalse(result.deduplication.enabled)
        self.assertEqual(result.deduplication.input_count, 11)
        self.assertEqual(result.deduplication.unique_count, 11)
        self.assertEqual(result.deduplication.duplicate_count, 0)
        self.assertEqual(result.deduplication.retained_count, 11)
        self.assertEqual((len(result.train), len(result.validation), len(result.test)), (9, 1, 1))
        self.assertEqual(Counter(result.train + result.validation + result.test), Counter(items))
        self.assertEqual((result.train + result.validation + result.test).count(1), 2)

    def test_generic_conflict_policies_drop_or_keep_first(self):
        """通用对象也要先按 key 和 label 处理冲突，再按 seed 划分。"""
        samples = [("same", True), ("same", False)] + [
            (f"message{i}", True) for i in range(10)
        ]
        options = dict(seed=3, key=lambda item: item[0], label=lambda item: item[1])
        dropped = split_dataset(samples, **options)
        self.assertEqual(dropped.deduplication.input_count, 12)
        self.assertEqual(dropped.deduplication.unique_count, 11)
        self.assertEqual(dropped.deduplication.duplicate_count, 1)
        self.assertEqual(dropped.deduplication.conflicting_group_count, 1)
        self.assertEqual(dropped.deduplication.conflict_dropped_count, 1)
        self.assertEqual(dropped.deduplication.retained_count, 10)
        combined = dropped.train + dropped.validation + dropped.test
        self.assertNotIn("same", [item[0] for item in combined])
        self.assertEqual(len(combined), 10)

        first = split_dataset(samples, conflict_policy="first", **options)
        self.assertEqual(first.deduplication.retained_count, 11)
        self.assertEqual(first.deduplication.conflict_dropped_count, 0)
        first_same = [
            item for item in first.train + first.validation + first.test
            if item[0] == "same"
        ]
        self.assertEqual(first_same, [("same", True)])

        raw = split_dataset(samples, deduplicate=False, **options)
        self.assertFalse(raw.deduplication.enabled)
        self.assertEqual(raw.deduplication.retained_count, 12)
        self.assertEqual(len(raw.train + raw.validation + raw.test), 12)

    def test_empty_dataset_gives_three_empty_splits_and_records_options(self):
        """空输入返回三份空列表，不抛异常，仍记录种子与比例。"""
        result = split_dataset([], seed=99)
        self.assertEqual((result.train, result.validation, result.test), ([], [], []))
        self.assertEqual((result.seed, result.validation_ratio, result.test_ratio), (99, 0.1, 0.1))
        self.assertTrue(result.deduplication.enabled)
        self.assertEqual(result.deduplication.retained_count, 0)

    def test_too_few_unique_samples_is_rejected_after_deduplication(self):
        """去重后只剩 2 条时无法三份非空；关闭去重保留 3 条则可以划分。"""
        with self.assertRaisesRegex(ValueError, "at least three unique samples"):
            split_dataset(["x", "x", "y"], seed=42)
        with self.assertRaisesRegex(ValueError, "at least three unique samples"):
            split_dataset(["only"], seed=42)
        allowed = split_dataset(["x", "x", "y"], seed=42, deduplicate=False)
        self.assertEqual((len(allowed.train), len(allowed.validation), len(allowed.test)), (1, 1, 1))

    def test_a_single_string_is_not_mistaken_for_a_dataset(self):
        """误把一条文本当成整个数据集时拒绝，而不是按字符拆分。"""
        for bad in ("hello world", b"hello world", bytearray(b"hello")):
            with self.subTest(kind=type(bad).__name__):
                with self.assertRaisesRegex(TypeError, "not a single str/bytes"):
                    split_dataset(bad, seed=42)  # type: ignore[arg-type]

    def test_invalid_options_are_rejected(self):
        """无效种子、比例、策略和回调都应显式报错。"""
        for bad in (None, 1.5, True, False, "42"):
            with self.subTest(seed=bad):
                with self.assertRaisesRegex(TypeError, "seed must be an int"):
                    split_dataset(range(20), seed=bad)  # type: ignore[arg-type]
        for bad in (0, 1, -0.1, 1.01, float("nan"), float("inf")):
            with self.subTest(ratio=bad):
                with self.assertRaises(ValueError):
                    split_dataset(range(20), validation_ratio=bad)
                with self.assertRaises(ValueError):
                    split_dataset(range(20), test_ratio=bad)
        with self.assertRaisesRegex(ValueError, "must be less than 1"):
            split_dataset(range(20), validation_ratio=0.5, test_ratio=0.5)
        with self.assertRaises(TypeError):
            split_dataset(range(20), deduplicate="yes")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "conflict_policy"):
            split_dataset(range(20), conflict_policy="last")
        with self.assertRaises(TypeError):
            split_dataset(range(20), key=3)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            split_dataset(range(20), label=3)  # type: ignore[arg-type]


class PrepareSplitsTests(unittest.TestCase):
    """验证归一化、统计、去重和划分的内存组合顺序。"""

    def test_composes_normalization_then_dedup_then_split_exactly(self):
        """组合结果与手动依次调用三个函数一致，且去重对归一化文本生效。"""
        raw, normalized_texts = raw_with_duplicates_and_conflict(40, "zh")
        expected_normalized, expected_stats = process_samples(raw)
        expected_split = split_dataset(
            expected_normalized,
            seed=17,
            validation_ratio=0.1,
            test_ratio=0.2,
            key=lambda sample: sample.text,
            label=lambda sample: sample.is_normal,
        )

        prepared = prepare_splits(raw, seed=17, validation_ratio=0.1, test_ratio=0.2)
        self.assertIsInstance(prepared, PreparedDataset)
        self.assertEqual(prepared.train, expected_split.train)
        self.assertEqual(prepared.validation, expected_split.validation)
        self.assertEqual(prepared.test, expected_split.test)
        self.assertEqual(prepared.deduplication, expected_split.deduplication)
        self.assertEqual(prepared.statistics, expected_stats)
        self.assertEqual(prepared.statistics["emitted_samples"], len(expected_normalized))
        self.assertEqual((prepared.seed, prepared.validation_ratio, prepared.test_ratio), (17, 0.1, 0.2))

        self.assertEqual(prepared.deduplication.enabled, True)
        self.assertEqual(prepared.deduplication.input_count, len(expected_normalized))
        self.assertEqual(prepared.deduplication.input_count, 43)
        self.assertEqual(prepared.deduplication.unique_count, 40)
        self.assertEqual(prepared.deduplication.duplicate_count, 3)
        self.assertEqual(prepared.deduplication.conflicting_group_count, 1)
        self.assertEqual(prepared.deduplication.conflict_dropped_count, 1)
        self.assertEqual(prepared.deduplication.retained_count, 39)
        self.assertEqual((len(prepared.train), len(prepared.validation), len(prepared.test)), (27, 4, 8))

        combined = prepared.train + prepared.validation + prepared.test
        texts = [sample.text for sample in combined]
        self.assertEqual(len(set(texts)), 39)
        self.assertNotIn(normalized_texts[2], texts)  # 冲突组整组移除。
        self.assertEqual(texts.count(normalized_texts[0]), 1)  # 普通重复只留一条。
        self.assertEqual(sum(sample.text == "" for sample in combined), 0)
        # 统计应仍是去重前的归一化统计，而不是去重后的样本数。
        self.assertEqual(prepared.statistics["emitted_samples"], 43)

    def test_default_options_are_about_8_to_1_to_1_and_reproducible(self):
        """默认种子与比例可复现，100 条唯一数据得到 80/10/10。"""
        raw = synthetic_raw_samples(100)
        first = prepare_splits(raw)
        second = prepare_splits(raw)
        self.assertEqual(first, second)
        self.assertEqual((len(first.train), len(first.validation), len(first.test)), (80, 10, 10))
        self.assertEqual((first.seed, first.validation_ratio, first.test_ratio), (42, 0.1, 0.1))
        self.assertFalse(first.deduplication.enabled is False)
        self.assertEqual(first.deduplication.duplicate_count, 0)

    def test_conflict_policy_first_keeps_first_normalized_sample(self):
        """同一归一化文本出现正常和垃圾标签时，first 只保留首次出现者的标签。"""
        raw, normalized_texts = raw_with_duplicates_and_conflict(20, "zh")
        # 原始第 3 条是正常标签（0），后面附加的相反标签是垃圾（1）。
        first = prepare_splits(raw, seed=9, conflict_policy="first")
        self.assertEqual(first.deduplication.conflict_dropped_count, 0)
        self.assertEqual(first.deduplication.conflicting_group_count, 1)
        self.assertEqual(first.deduplication.input_count, 23)
        self.assertEqual(first.deduplication.retained_count, 20)
        kept = [
            sample for sample in first.train + first.validation + first.test
            if sample.text == normalized_texts[2]
        ]
        self.assertEqual(len(kept), 1)
        self.assertTrue(kept[0].is_normal)

        dropped = prepare_splits(raw, seed=9)
        self.assertNotIn(normalized_texts[2], [sample.text for sample in dropped.train + dropped.validation + dropped.test])

    def test_drop_empty_is_different_from_deduplication(self):
        """drop_empty 先移除两条空文本，再由去重合并剩余重复；两者计数不同。"""
        raw = ["0\t", "0\t  ", "0\thello", "1\twin", "1\tbye", "0\tok", "1\tnope"]
        kept = prepare_splits(raw, seed=9, drop_empty=True)
        self.assertEqual(kept.statistics["total_samples"], 7)
        self.assertEqual(kept.statistics["emitted_samples"], 5)
        self.assertEqual(kept.statistics["dropped_empty_samples"], 2)
        self.assertEqual(kept.deduplication.input_count, 5)
        self.assertEqual(kept.deduplication.duplicate_count, 0)
        self.assertEqual(kept.deduplication.retained_count, 5)
        self.assertEqual((len(kept.train), len(kept.validation), len(kept.test)), (3, 1, 1))
        self.assertNotIn("", [sample.text for sample in kept.train + kept.validation + kept.test])

        default = prepare_splits(raw, seed=9)
        self.assertEqual(default.statistics["dropped_empty_samples"], 0)
        self.assertEqual(default.statistics["emitted_samples"], 7)
        self.assertEqual(default.deduplication.input_count, 7)
        self.assertEqual(default.deduplication.duplicate_count, 1)
        self.assertEqual(default.deduplication.retained_count, 6)
        combined = default.train + default.validation + default.test
        self.assertEqual(sum(sample.text == "" for sample in combined), 1)
        self.assertEqual((len(default.train), len(default.validation), len(default.test)), (4, 1, 1))

        raw_disabled = prepare_splits(raw, seed=9, deduplicate=False)
        self.assertFalse(raw_disabled.deduplication.enabled)
        self.assertEqual(raw_disabled.deduplication.retained_count, 7)
        combined_raw = raw_disabled.train + raw_disabled.validation + raw_disabled.test
        self.assertEqual(sum(sample.text == "" for sample in combined_raw), 2)

    def test_bad_sample_is_rejected_without_producing_a_split(self):
        """归一化格式错误继续抛出原有的 SampleFormatError。"""
        with self.assertRaises(SampleFormatError):
            prepare_splits(["0\tok", "not_a_labeled_sample"])
        with self.assertRaises(TypeError):
            prepare_splits("0\thello")  # type: ignore[arg-type]


class SummaryTests(unittest.TestCase):
    """验证子集计数函数。"""

    def test_summarize_samples_counts_labels_and_empty_text(self):
        """统计四个键：总数、正常、垃圾、空文本；垃圾由总数减正常得到。"""
        samples = [
            NormalizedSample(True, ""),
            NormalizedSample(True, "hello"),
            NormalizedSample(False, "win"),
            NormalizedSample(False, "win"),
        ]
        self.assertEqual(
            summarize_samples(samples),
            {"samples": 4, "normal_samples": 2, "spam_samples": 2, "empty_samples": 1},
        )
        self.assertEqual(
            summarize_samples([]),
            {"samples": 0, "normal_samples": 0, "spam_samples": 0, "empty_samples": 0},
        )


class PipelineFileTests(unittest.TestCase):
    """验证单文件写盘、哈希、清单条目和报告内容。"""

    def test_file_pipeline_writes_three_splits_and_deduplicated_statistics(self):
        """CSV 与内存组合逐行一致；只写去重保留的数据，并记录去重前统计。"""
        raw, normalized_texts = raw_with_duplicates_and_conflict(40, "zh")
        with workspace_temp_dir() as tmp:
            source = tmp / "zh_raw.txt"
            source.write_bytes(("\r\n".join(raw) + "\r\n").encode("utf-8-sig"))
            before = source.read_bytes()
            output_dir = tmp / "output"

            entry = process_dataset_file(
                source,
                output_dir,
                stem="chinese",
                seed=23,
                validation_ratio=0.1,
                test_ratio=0.2,
            )

            self.assertEqual(source.read_bytes(), before)  # 输入文件只读。
            self.assertEqual(entry["seed"], 23)
            self.assertEqual(entry["requested_validation_ratio"], 0.1)
            self.assertEqual(entry["requested_test_ratio"], 0.2)
            self.assertEqual(entry["normalized_samples"], 43)
            self.assertEqual(entry["retained_samples"], 39)
            self.assertEqual(entry["source_sha256"], hashlib.sha256(before).hexdigest())
            self.assertEqual(entry["source_path"].rsplit("/", 1)[-1], "zh_raw.txt")
            self.assertFalse(Path(entry["source_path"]).is_absolute())
            self.assertNotIn("\\", entry["source_path"])

            expected = prepare_splits(raw, seed=23, validation_ratio=0.1, test_ratio=0.2)
            self.assertEqual(entry["normalization_statistics"], expected.statistics)
            self.assertEqual(entry["deduplication"], asdict(expected.deduplication))
            self.assertEqual(
                entry["deduplication"],
                {
                    "enabled": True,
                    "input_count": 43,
                    "unique_count": 40,
                    "duplicate_count": 3,
                    "conflicting_group_count": 1,
                    "conflict_dropped_count": 1,
                    "retained_count": 39,
                },
            )
            self.assertEqual(
                entry["overlap_audit"],
                {
                    "train_validation_shared_texts": 0,
                    "train_test_shared_texts": 0,
                    "validation_test_shared_texts": 0,
                },
            )

            counts = {
                part: entry[part]["statistics"]["samples"]
                for part in ("train", "validation", "test")
            }
            self.assertEqual(counts, {"train": 27, "validation": 4, "test": 8})
            all_rows: list[tuple[int, str]] = []
            for part in ("train", "validation", "test"):
                output_path = output_dir / part / entry[part]["file"]
                self.assertEqual(entry[part]["file"], "chinese.csv")
                self.assertTrue(output_path.is_file())
                self.assertEqual(len(list((output_dir / part).iterdir())), 1)
                self.assertEqual(
                    entry[part]["sha256"], hashlib.sha256(output_path.read_bytes()).hexdigest()
                )
                self.assertTrue(entry[part]["path"].endswith(f"/output/{part}/chinese.csv"))
                self.assertFalse(Path(entry[part]["path"]).is_absolute())
                self.assertNotIn("\\", entry[part]["path"])
                actual_rows = read_normalized_csv(output_path)
                self.assertEqual(actual_rows, rows_of(getattr(expected, part)))
                all_rows.extend(actual_rows)
                self.assertEqual(
                    entry[part]["statistics"], summarize_samples(getattr(expected, part))
                )

            # 43 条归一化后去掉了 3 条普通重复副本和 2 条冲突组原始行，最终 39 条。
            self.assertEqual(len(all_rows), 39)
            self.assertEqual(len({text for _, text in all_rows}), 39)
            self.assertEqual([text for _, text in all_rows].count(normalized_texts[0]), 1)
            self.assertNotIn(normalized_texts[2], [text for _, text in all_rows])
            self.assertFalse(any(text == "" for _, text in all_rows))

    def test_first_policy_and_disabled_dedup_on_file_pipeline(self):
        """文件级函数的冲突 first 与关闭去重选项实际影响 CSV 和清单条目。"""
        raw, normalized_texts = raw_with_duplicates_and_conflict(12, "zh")
        expected_first = prepare_splits(raw, seed=5, conflict_policy="first")
        expected_raw = prepare_splits(raw, seed=5, deduplicate=False)
        with workspace_temp_dir() as tmp:
            source = tmp / "raw.txt"
            source.write_text("\n".join(raw) + "\n", encoding="utf-8")
            first_entry = process_dataset_file(
                source, tmp / "firstout", stem="chinese", seed=5, conflict_policy="first"
            )
            raw_entry = process_dataset_file(
                source, tmp / "rawout", stem="chinese", seed=5, deduplicate=False
            )
            self.assertEqual(first_entry["retained_samples"], 12)
            self.assertEqual(first_entry["deduplication"], asdict(expected_first.deduplication))
            self.assertEqual(first_entry["deduplication"]["conflict_dropped_count"], 0)
            self.assertEqual(first_entry["deduplication"]["conflicting_group_count"], 1)
            first_rows = []
            for part in ("train", "validation", "test"):
                first_rows.extend(read_normalized_csv(tmp / "firstout" / part / "chinese.csv"))
            self.assertEqual(first_rows, rows_of(expected_first.train + expected_first.validation + expected_first.test))
            matching = [row for row in first_rows if row[1] == normalized_texts[2]]
            self.assertEqual(matching, [(1, normalized_texts[2])])

            self.assertEqual(raw_entry["retained_samples"], 15)
            self.assertEqual(raw_entry["deduplication"], asdict(expected_raw.deduplication))
            self.assertFalse(raw_entry["deduplication"]["enabled"])
            self.assertEqual(raw_entry["deduplication"]["duplicate_count"], 0)
            raw_rows = []
            for part in ("train", "validation", "test"):
                raw_rows.extend(read_normalized_csv(tmp / "rawout" / part / "chinese.csv"))
            self.assertEqual(raw_rows, rows_of(expected_raw.train + expected_raw.validation + expected_raw.test))
            self.assertEqual(len(raw_rows), 15)
            self.assertGreaterEqual(len(raw_rows), len(first_rows) + 2)

    def test_malformed_line_error_names_the_physical_line_before_writing(self):
        """坏标签行在写文件之前报错，错误包含文件名和物理行号。"""
        with workspace_temp_dir() as tmp:
            source = tmp / "raw.txt"
            source.write_text("0\tok\n1\tgood\nnot labeled\n", encoding="utf-8")
            output_dir = tmp / "out"
            with self.assertRaisesRegex(
                SampleFormatError, r"raw\.txt: line 3: expected .*no TAB"
            ):
                process_dataset_file(source, output_dir, stem="bad", seed=42)
            self.assertFalse(output_dir.exists())


class PipelineCliAndReportTests(unittest.TestCase):
    """验证命令行启动、两个数据集的结果、清单与中文报告。"""

    def test_main_cli_runs_dedup_three_way_split_and_writes_manifest(self):
        """命令行默认去重并写三份 CSV；种子、比例、统计和报告均可追溯。"""
        zh_raw, zh_texts = raw_with_duplicates_and_conflict(40, "zh")
        en_raw, en_texts = raw_with_duplicates_and_conflict(30, "en")
        with workspace_temp_dir() as tmp:
            zh_path = tmp / "zh.txt"
            en_path = tmp / "en.txt"
            zh_path.write_text("\n".join(zh_raw) + "\n", encoding="utf-8")
            en_path.write_text("\n".join(en_raw) + "\n", encoding="utf-8")
            before_zh = zh_path.read_bytes()
            before_en = en_path.read_bytes()
            out_dir = tmp / "result"
            report_dir = tmp / "reports"

            captured = io.StringIO()
            with redirect_stdout(captured):
                status = main(
                    [
                        "--zh", str(zh_path),
                        "--en", str(en_path),
                        "--out-dir", str(out_dir),
                        "--report-dir", str(report_dir),
                        "--seed", "31415",
                        "--validation-ratio", "0.1",
                        "--test-ratio", "0.2",
                    ]
                )
            self.assertEqual(status, 0)
            stdout = captured.getvalue()
            self.assertIn("seed=31415 validation_ratio=0.1 test_ratio=0.2 deduplicate=True conflict_policy=drop", stdout)
            self.assertIn("[zh] normalized=43 unique=40 conflicts_dropped=1 retained=39 train=27 validation=4 test=8", stdout)
            self.assertIn("[en] normalized=33 unique=30 conflicts_dropped=1 retained=29 train=20 validation=3 test=6", stdout)

            manifest_path = report_dir / "splitmanifest.json"
            report_path = report_dir / "splitreport.md"
            self.assertTrue(manifest_path.is_file())
            self.assertTrue(report_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            options = manifest["options"]
            self.assertEqual(options["seed"], 31415)
            self.assertEqual(options["validation_ratio"], 0.1)
            self.assertEqual(options["test_ratio"], 0.2)
            self.assertTrue(options["deduplicate"])
            self.assertEqual(options["conflict_policy"], "drop")
            self.assertEqual(options["deduplication_key"], "normalized text (exact match)")
            self.assertFalse(options["stratified"])
            self.assertEqual(set(manifest["datasets"]), {"zh", "en"})
            self.assertEqual(manifest["datasets"]["zh"]["seed"], 31415)
            self.assertEqual(manifest["datasets"]["en"]["seed"], 31415)
            self.assertEqual(manifest["csv_format"]["columns"], ["is_normal", "text"])
            self.assertEqual(manifest["paths_relative_to"], "spamclassifier root")

            self.assertEqual(manifest["total"]["all"]["samples"], 68)
            self.assertEqual(manifest["total"]["normalized_samples"], 76)
            self.assertEqual(manifest["total"]["retained_samples"], 68)
            self.assertEqual(manifest["total"]["removed_samples"], 8)
            self.assertEqual(manifest["total"]["train"]["samples"], 47)
            self.assertEqual(manifest["total"]["validation"]["samples"], 7)
            self.assertEqual(manifest["total"]["test"]["samples"], 14)
            self.assertAlmostEqual(manifest["total"]["actual_train_ratio"], 47 / 68, places=7)
            self.assertAlmostEqual(manifest["total"]["actual_validation_ratio"], 7 / 68, places=7)
            self.assertAlmostEqual(manifest["total"]["actual_test_ratio"], 14 / 68, places=7)

            expected_sets = {
                "zh": (
                    zh_raw,
                    "chinese",
                    "zh.txt",
                    zh_texts,
                    {"train": 27, "validation": 4, "test": 8},
                ),
                "en": (
                    en_raw,
                    "english",
                    "en.txt",
                    en_texts,
                    {"train": 20, "validation": 3, "test": 6},
                ),
            }
            for key, (raw, language, source_name, normalized_texts, expected_counts) in expected_sets.items():
                dataset = manifest["datasets"][key]
                self.assertEqual(dataset["source_path"].rsplit("/", 1)[-1], source_name)
                self.assertFalse(Path(dataset["source_path"]).is_absolute())
                expected = prepare_splits(
                    raw, seed=31415, validation_ratio=0.1, test_ratio=0.2
                )
                self.assertEqual(dataset["deduplication"], asdict(expected.deduplication))
                self.assertEqual(dataset["normalization_statistics"], expected.statistics)
                self.assertEqual(dataset["retained_samples"], sum(expected_counts.values()))
                self.assertEqual(dataset["normalized_samples"], expected.statistics["emitted_samples"])
                self.assertEqual(dataset["overlap_audit"], {
                    "train_validation_shared_texts": 0,
                    "train_test_shared_texts": 0,
                    "validation_test_shared_texts": 0,
                })
                all_rows: list[tuple[int, str]] = []
                for part in ("train", "validation", "test"):
                    recorded_path = dataset[part]["path"]
                    self.assertTrue(recorded_path.endswith(f"/result/{part}/{language}.csv"))
                    self.assertFalse(Path(recorded_path).is_absolute())
                    self.assertNotIn("\\", recorded_path)
                    output_path = out_dir / part / f"{language}.csv"
                    self.assertTrue(output_path.is_file())
                    self.assertEqual(dataset[part]["statistics"]["samples"], expected_counts[part])
                    actual = read_normalized_csv(output_path)
                    self.assertEqual(actual, rows_of(getattr(expected, part)))
                    self.assertEqual(dataset[part]["sha256"], hashlib.sha256(output_path.read_bytes()).hexdigest())
                    all_rows.extend(actual)
                self.assertEqual(len(all_rows), dataset["retained_samples"])
                self.assertEqual(len({text for _, text in all_rows}), len(all_rows))
                self.assertNotIn(normalized_texts[2], [text for _, text in all_rows])
                self.assertEqual([text for _, text in all_rows].count(normalized_texts[0]), 1)

            report_text = report_path.read_text(encoding="utf-8")
            for marker in (
                "`31415`",
                "## 去重结果",
                "## 划分结果",
                "## 集合间文本重叠审计",
                "训练集",
                "未按标签分层",
                "整组丢弃",
                "output/train/chinese.csv",
                "functions/splitting/pipeline.py",
            ):
                self.assertIn(marker, report_text)
            self.assertIn("| **合计** | 训练集 | — | 47 |", report_text)
            self.assertIn("| **合计** | 验证集 | — | 7 |", report_text)
            self.assertIn("| **合计** | 测试集 | — | 14 |", report_text)
            self.assertEqual(report_text, render_split_report(manifest))
            self.assertEqual(zh_path.read_bytes(), before_zh)
            self.assertEqual(en_path.read_bytes(), before_en)

    def test_main_cli_exposes_keep_duplicates_and_first_policy(self):
        """两个新开关传递到结果：--keep-duplicates 关闭去重，--conflict-policy first 保留首条。"""
        raw, texts = raw_with_duplicates_and_conflict(20, "zh")
        with workspace_temp_dir() as tmp:
            source = tmp / "zh.txt"
            other = tmp / "en.txt"
            source.write_text("\n".join(raw) + "\n", encoding="utf-8")
            other.write_text("\n".join(synthetic_raw_samples(12, "en")) + "\n", encoding="utf-8")

            report_dir = tmp / "reportsfirst"
            with redirect_stdout(io.StringIO()):
                status = main(
                    [
                        "--zh", str(source), "--en", str(other),
                        "--out-dir", str(tmp / "firstout"), "--report-dir", str(report_dir),
                        "--seed", "8", "--validation-ratio", "0.2", "--test-ratio", "0.2",
                        "--conflict-policy", "first",
                    ]
                )
            self.assertEqual(status, 0)
            first_manifest = json.loads((report_dir / "splitmanifest.json").read_text(encoding="utf-8"))
            self.assertTrue(first_manifest["options"]["deduplicate"])
            self.assertEqual(first_manifest["options"]["conflict_policy"], "first")
            zh_first = first_manifest["datasets"]["zh"]
            self.assertEqual(zh_first["deduplication"]["input_count"], 23)
            self.assertEqual(zh_first["deduplication"]["conflict_dropped_count"], 0)
            self.assertEqual(zh_first["retained_samples"], 20)
            first_rows = []
            for part in ("train", "validation", "test"):
                first_rows.extend(read_normalized_csv(tmp / "firstout" / part / "chinese.csv"))
            self.assertEqual([row for row in first_rows if row[1] == texts[2]], [(1, texts[2])])
            self.assertIn("冲突策略为 `first`", (report_dir / "splitreport.md").read_text(encoding="utf-8"))

            report_dir = tmp / "reportsraw"
            with redirect_stdout(io.StringIO()):
                status = main(
                    [
                        "--zh", str(source), "--en", str(other),
                        "--out-dir", str(tmp / "rawout"), "--report-dir", str(report_dir),
                        "--seed", "8", "--validation-ratio", "0.2", "--test-ratio", "0.2",
                        "--keep-duplicates", "--conflict-policy", "first",
                    ]
                )
            self.assertEqual(status, 0)
            raw_manifest = json.loads((report_dir / "splitmanifest.json").read_text(encoding="utf-8"))
            self.assertFalse(raw_manifest["options"]["deduplicate"])
            self.assertEqual(raw_manifest["options"]["conflict_policy"], "not_applied")
            zh_raw = raw_manifest["datasets"]["zh"]
            self.assertFalse(zh_raw["deduplication"]["enabled"])
            self.assertEqual(zh_raw["deduplication"]["input_count"], 23)
            self.assertEqual(zh_raw["deduplication"]["duplicate_count"], 0)
            self.assertEqual(zh_raw["deduplication"]["conflict_dropped_count"], 0)
            self.assertEqual(zh_raw["retained_samples"], 23)
            report_text = (report_dir / "splitreport.md").read_text(encoding="utf-8")
            self.assertIn("未启用去重", report_text)
            self.assertTrue((tmp / "rawout" / "train" / "chinese.csv").is_file())
            self.assertTrue((tmp / "rawout" / "validation" / "chinese.csv").is_file())
            self.assertTrue((tmp / "rawout" / "test" / "chinese.csv").is_file())


class PackagedDefaultsTests(unittest.TestCase):
    """验证默认输入和输出路径始终锚定在包根目录。"""

    def test_default_inputs_and_output_are_anchored_at_package_root(self):
        """默认语料与输出目录是包根目录下的固定位置，不受工作目录影响。"""
        expected_root = Path(__file__).resolve().parents[2]
        self.assertEqual(PROJECT_ROOT, expected_root)
        self.assertEqual(PROJECT_ROOT.name, "spamclassifier")
        self.assertEqual(DEFAULT_ZH, PROJECT_ROOT / "datasets" / "chinese.txt")
        self.assertEqual(DEFAULT_EN, PROJECT_ROOT / "datasets" / "english.txt")
        self.assertEqual(DEFAULT_OUT_DIR, PROJECT_ROOT / "output")
        self.assertTrue(DEFAULT_ZH.is_file())
        self.assertTrue(DEFAULT_EN.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
