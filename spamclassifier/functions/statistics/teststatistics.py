"""针对 stats.py 和 processdatasets.py 的单元测试（使用标准库 unittest）。
在 ``spamclassifier`` 根目录下运行::
    python -X utf8 -m unittest discover -s functions/statistics -p "test*.py" -v
"""

from __future__ import annotations

import csv
import hashlib
import shutil
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path

from processdatasets import (
    CSV_COLUMNS,
    DEFAULT_EN,
    DEFAULT_OUT_DIR,
    DEFAULT_ZH,
    PROJECT_ROOT,
    combine_statistics,
    process_file,
    read_labeled_lines,
)
from stats import (
    NORMAL_LABELS,
    SPAM_LABELS,
    DatasetStatistics,
    NormalizedSample,
    SampleFormatError,
    parse_sample,
    process_samples,
)

TEST_TMP_ROOT = Path(__file__).resolve().parent / "testtmp"


@contextmanager
def workspace_temp_dir():
    """Create a normally-inherited workspace directory and remove it after."""
    TEST_TMP_ROOT.mkdir(exist_ok=True)
    directory = TEST_TMP_ROOT / f"case{uuid.uuid4().hex}"
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)
        try:
            TEST_TMP_ROOT.rmdir()  # remove the root only when it is empty
        except OSError:
            pass



class ParseSampleTests(unittest.TestCase):
    def test_label_schemes_map_to_the_same_is_normal_meaning(self):
        for label in NORMAL_LABELS:
            with self.subTest(label=label):
                self.assertEqual(parse_sample(f"{label}\thello"), (True, "hello"))
        for label in SPAM_LABELS:
            with self.subTest(label=label):
                self.assertEqual(parse_sample(f"{label}\tbuy now"), (False, "buy now"))

    def test_specific_chinese_and_english_labels(self):
        self.assertEqual(parse_sample("0\t你好"), (True, "你好"))
        self.assertEqual(parse_sample("1\t免费"), (False, "免费"))
        self.assertEqual(parse_sample("ham\thi"), (True, "hi"))
        self.assertEqual(parse_sample("spam\twin"), (False, "win"))

    def test_only_the_first_tab_separates_label_and_text(self):
        self.assertEqual(parse_sample("0\tcol1\tcol2"), (True, "col1\tcol2"))

    def test_empty_text_after_tab_is_a_valid_sample(self):
        self.assertEqual(parse_sample("0\t"), (True, ""))
        self.assertEqual(parse_sample("spam\t"), (False, ""))

    def test_parse_sample_does_not_normalize_text(self):
        raw_text = "  Ａ  &amp;  \r\n"
        self.assertEqual(parse_sample("ham\t" + raw_text), (True, raw_text))

    def test_internal_newline_is_allowed_in_a_complete_text(self):
        self.assertEqual(parse_sample("1\tline one\nline two"), (False, "line one\nline two"))

    def test_unknown_label_raises(self):
        for bad_label in ("2", "normal", "spam ", "", "HAM", "-1"):
            with self.subTest(label=bad_label):
                with self.assertRaisesRegex(SampleFormatError, "unknown label"):
                    parse_sample(f"{bad_label}\ttext")

    def test_missing_tab_raises(self):
        for bad_sample in ("ham", "just some text", ""):
            with self.subTest(sample=bad_sample):
                with self.assertRaisesRegex(SampleFormatError, "no TAB"):
                    parse_sample(bad_sample)

    def test_non_string_raises_type_error(self):
        for bad_sample in (None, b"ham\ttext", 123, ["ham", "text"]):
            with self.subTest(sample=bad_sample):
                with self.assertRaises(TypeError):
                    parse_sample(bad_sample)


class DatasetStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.raw_samples = [
            "ham\t Hello   WORLD \n",
            "spam\t<span>WIN</span>",
            "0\t",
            "1\t \u3000",
        ]
        self.raw_texts = [
            " Hello   WORLD \n",
            "<span>WIN</span>",
            "",
            " \u3000",
        ]
        self.normalized_texts = ["Hello WORLD", "<span>WIN</span>", "", ""]

    def test_add_sample_returns_both_pieces_merged(self):
        accumulator = DatasetStatistics()
        result = accumulator.add_sample("1\tＦＲＥＥ&amp; 聊\u200b天")
        self.assertIsInstance(result, NormalizedSample)
        self.assertIsInstance(result.is_normal, bool)
        self.assertFalse(result.is_normal)
        self.assertEqual(result.text, "FREE& 聊天")
        # NamedTuple keeps ordinary tuple unpacking.
        is_normal, text = result
        self.assertFalse(is_normal)
        self.assertEqual(text, "FREE& 聊天")

    def test_default_keeps_case_and_all_nonempty_samples(self):
        accumulator = DatasetStatistics()
        self.assertEqual(
            accumulator.add_sample("ham\t<b>Hello</b> &amp; WORLD"),
            NormalizedSample(True, "<b>Hello</b> & WORLD"),
        )

    def test_running_statistics_after_four_samples(self):
        accumulator = DatasetStatistics()
        results = [accumulator.add_sample(raw) for raw in self.raw_samples]
        self.assertEqual(
            results,
            [
                (True, "Hello WORLD"),
                (False, "<span>WIN</span>"),
                (True, ""),
                (False, ""),
            ],
        )
        summary = accumulator.summary()
        raw_total = sum(map(len, self.raw_texts))
        normalized_total = sum(map(len, self.normalized_texts))
        self.assertEqual(
            summary,
            {
                "total_samples": 4,
                "emitted_samples": 4,
                "normal_samples": 2,
                "spam_samples": 2,
                "changed_samples": 2,
                "empty_raw_samples": 1,
                "empty_normalized_samples": 2,
                "dropped_empty_samples": 0,
                "raw_total_chars": raw_total,
                "normalized_total_chars": normalized_total,
                "raw_mean_chars": round(raw_total / 4, 2),
                "normalized_mean_chars": round(normalized_total / 4, 2),
                "raw_min_chars": 0,
                "raw_max_chars": max(map(len, self.raw_texts)),
                "normalized_min_chars": 0,
                "normalized_max_chars": max(map(len, self.normalized_texts)),
            },
        )

    def test_summary_is_a_live_snapshot_updated_after_each_sample(self):
        accumulator = DatasetStatistics()
        first = accumulator.summary()
        self.assertEqual(first["total_samples"], 0)
        self.assertEqual(first["emitted_samples"], 0)
        self.assertIsNone(first["raw_mean_chars"])
        self.assertIsNone(first["normalized_min_chars"])

        accumulator.add_sample("0\thello")
        second = accumulator.summary()
        self.assertEqual(second["total_samples"], 1)
        self.assertEqual(second["normal_samples"], 1)
        self.assertEqual(second["emitted_samples"], 1)
        self.assertEqual(first["total_samples"], 0)  # old snapshot was not mutated

        accumulator.add_sample("spam\twin")
        third = accumulator.summary()
        self.assertEqual(third["total_samples"], 2)
        self.assertEqual(third["emitted_samples"], 2)
        self.assertEqual(third["normal_samples"], 1)
        self.assertEqual(third["spam_samples"], 1)

    def test_drop_empty_option_filters_the_returned_sample_only(self):
        accumulator = DatasetStatistics(drop_empty=True)
        results = [accumulator.add_sample(raw) for raw in self.raw_samples]
        self.assertEqual(results[0], (True, "Hello WORLD"))
        self.assertEqual(results[1], (False, "<span>WIN</span>"))
        self.assertIsNone(results[2])
        self.assertIsNone(results[3])

        summary = accumulator.summary()
        self.assertEqual(summary["total_samples"], 4)
        self.assertEqual(summary["emitted_samples"], 2)
        self.assertEqual(summary["dropped_empty_samples"], 2)
        self.assertEqual(summary["empty_normalized_samples"], 2)
        # Label counts still describe every accepted input sample.
        self.assertEqual(summary["normal_samples"], 2)
        self.assertEqual(summary["spam_samples"], 2)

    def test_default_does_not_drop_empty_samples(self):
        accumulator = DatasetStatistics()
        self.assertEqual(accumulator.add_sample("spam\t"), (False, ""))
        self.assertEqual(accumulator.summary()["emitted_samples"], 1)
        self.assertEqual(accumulator.summary()["dropped_empty_samples"], 0)

    def test_invalid_samples_raise_and_do_not_change_counters(self):
        accumulator = DatasetStatistics()
        accumulator.add_sample("ham\tok")
        before = accumulator.summary()
        invalid_samples = ("missing tab", "unknown\ttext", "", None, 42)
        for bad_sample in invalid_samples:
            with self.subTest(sample=bad_sample):
                with self.assertRaises((SampleFormatError, TypeError)):
                    accumulator.add_sample(bad_sample)
                self.assertEqual(accumulator.summary(), before)

    def test_drop_empty_must_be_a_bool(self):
        with self.assertRaises(TypeError):
            DatasetStatistics(drop_empty=1)

    def test_mixed_label_vocabulary_is_handled_per_sample(self):
        accumulator = DatasetStatistics()
        accumulator.add_sample("0\t正常")
        accumulator.add_sample("1\t垃圾")
        accumulator.add_sample("ham\tham")
        accumulator.add_sample("spam\tspam")
        summary = accumulator.summary()
        self.assertEqual(summary["normal_samples"], 2)
        self.assertEqual(summary["spam_samples"], 2)
        self.assertEqual(summary["total_samples"], 4)


class ProcessSamplesTests(unittest.TestCase):
    def test_process_samples_returns_normalized_list_and_stats(self):
        samples = [
            "0\t你好，世界！",
            "1\tFree http://example.com/a?x=1&amp;y=2 !!!",
            "ham\tmulti   space",
        ]
        normalized, stats = process_samples(samples)
        self.assertEqual(
            normalized,
            [
                NormalizedSample(True, "你好,世界!"),
                NormalizedSample(False, "Free http://example.com/a?x=1&y=2 !!!"),
                NormalizedSample(True, "multi space"),
            ],
        )
        self.assertEqual(stats["total_samples"], 3)
        self.assertEqual(stats["normal_samples"], 2)
        self.assertEqual(stats["spam_samples"], 1)
        self.assertEqual(stats["changed_samples"], 3)

    def test_process_samples_accepts_a_generator(self):
        normalized, stats = process_samples(s for s in ["0\ta", "1\tb"])
        self.assertEqual([sample.text for sample in normalized], ["a", "b"])
        self.assertEqual(stats["total_samples"], 2)

    def test_process_samples_drop_empty(self):
        normalized, stats = process_samples(["0\ta", "1\t ", "ham\tb"], drop_empty=True)
        self.assertEqual(normalized, [(True, "a"), (True, "b")])
        self.assertEqual(stats["total_samples"], 3)
        self.assertEqual(stats["emitted_samples"], 2)
        self.assertEqual(stats["dropped_empty_samples"], 1)

    def test_process_samples_rejects_a_bare_string(self):
        with self.assertRaises(TypeError):
            process_samples("0\tnot a list of samples")

    def test_empty_input_has_zero_stats_and_no_undefined_minimum(self):
        normalized, stats = process_samples([])
        self.assertEqual(normalized, [])
        self.assertEqual(stats["total_samples"], 0)
        self.assertEqual(stats["emitted_samples"], 0)
        self.assertIsNone(stats["raw_mean_chars"])
        self.assertIsNone(stats["normalized_max_chars"])


class ProcessFileTests(unittest.TestCase):
    RAW_CONTENT = (
        '0\tHello, "world"! \r\n'
        "1\t  spam\u3000now  \n"
        "ham\tfish &amp; chips\n"
        "spam\t\n"
        "0\tpath\twith\ttab\n"
    )

    def setUp(self):
        TEST_TMP_ROOT.mkdir(exist_ok=True)

    def _write_source(self, directory: Path, content: str = RAW_CONTENT) -> Path:
        source = directory / "raw.txt"
        source.write_bytes(b"\xef\xbb\xbf" + content.encode("utf-8"))
        return source

    def test_process_file_writes_csv_and_returns_verifiable_stats(self):
        with workspace_temp_dir() as tmp:
            directory = Path(tmp)
            source = self._write_source(directory)
            output = directory / "normalized.csv"
            result = process_file(source, output)

            self.assertEqual(result["source_file"], "raw.txt")
            self.assertEqual(result["output_file"], "normalized.csv")
            self.assertEqual(
                result["source_sha256"], hashlib.sha256(source.read_bytes()).hexdigest()
            )
            self.assertTrue(output.read_bytes().startswith(b"\xef\xbb\xbf"))
            self.assertEqual(
                result["output_sha256"],
                hashlib.sha256(output.read_bytes()).hexdigest(),
            )
            self.assertNotIn(b"\r\n", output.read_bytes())

            with output.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(tuple(rows[0]), CSV_COLUMNS)
            self.assertEqual(
                rows[1:],
                [
                    ["1", 'Hello, "world"!'],
                    ["0", "spam now"],
                    ["1", "fish & chips"],
                    ["0", ""],
                    ["1", "path with tab"],
                ],
            )

            stats = result["statistics"]
            self.assertEqual(stats["total_samples"], 5)
            self.assertEqual(stats["emitted_samples"], 5)
            self.assertEqual(stats["normal_samples"], 3)
            self.assertEqual(stats["spam_samples"], 2)
            self.assertEqual(stats["changed_samples"], 4)
            self.assertEqual(stats["empty_raw_samples"], 1)
            self.assertEqual(stats["empty_normalized_samples"], 1)
            self.assertEqual(stats["dropped_empty_samples"], 0)

    def test_process_file_can_explicitly_drop_empty_text(self):
        with workspace_temp_dir() as tmp:
            directory = Path(tmp)
            source = self._write_source(directory)
            output = directory / "normalized.csv"
            result = process_file(source, output, drop_empty=True)
            with output.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(len(rows), 5)  # header + four non-empty samples
            self.assertNotIn(["0", ""], rows)
            stats = result["statistics"]
            self.assertEqual(stats["total_samples"], 5)
            self.assertEqual(stats["emitted_samples"], 4)
            self.assertEqual(stats["dropped_empty_samples"], 1)

    def test_malformed_line_reports_physical_line_number_and_writes_nothing(self):
        with workspace_temp_dir() as tmp:
            directory = Path(tmp)
            source = self._write_source(
                directory, "ham\tok\nbroken line\nspam\tlater\n"
            )
            output = directory / "normalized.csv"
            with self.assertRaisesRegex(SampleFormatError, r"raw\.txt: line 2:.*no TAB"):
                process_file(source, output)
            self.assertFalse(output.exists())

    def test_unknown_label_reports_line_number(self):
        with workspace_temp_dir() as tmp:
            directory = Path(tmp)
            source = self._write_source(directory, "ham\tok\nmaybe\tbad\n")
            output = directory / "normalized.csv"
            with self.assertRaisesRegex(SampleFormatError, r"raw\.txt: line 2:.*unknown label"):
                process_file(source, output)
            self.assertFalse(output.exists())

    def test_read_labeled_lines_accepts_bom_crlf_and_trailing_newlines(self):
        with workspace_temp_dir() as tmp:
            source = Path(tmp) / "sample.txt"
            payload = b"\xef\xbb\xbf0\t\r\nham\tok\r\n\n\n"
            source.write_bytes(payload)
            lines, sha256 = read_labeled_lines(source)
            self.assertEqual(lines, ["0\t", "ham\tok"])
            self.assertEqual(sha256, hashlib.sha256(payload).hexdigest())


class CombineStatisticsTests(unittest.TestCase):
    def test_combine_sums_counts_and_recomputes_means_and_ranges(self):
        zh_stats = process_samples(["0\thello", "1\t", "ham\t世界"])[1]
        en_stats = process_samples(["spam\tfree money", "ham\t", "0\ta\tb"])[1]
        combined = combine_statistics([zh_stats, en_stats])

        self.assertEqual(combined["total_samples"], 6)
        self.assertEqual(combined["emitted_samples"], 6)
        self.assertEqual(combined["normal_samples"], 4)
        self.assertEqual(combined["spam_samples"], 2)
        self.assertEqual(combined["empty_raw_samples"], 2)
        self.assertEqual(combined["empty_normalized_samples"], 2)
        self.assertEqual(
            combined["raw_total_chars"],
            zh_stats["raw_total_chars"] + en_stats["raw_total_chars"],
        )
        self.assertEqual(
            combined["normalized_total_chars"],
            zh_stats["normalized_total_chars"] + en_stats["normalized_total_chars"],
        )
        self.assertEqual(
            combined["raw_mean_chars"],
            round(combined["raw_total_chars"] / 6, 2),
        )
        self.assertEqual(combined["normalized_mean_chars"], 3.33)
        self.assertEqual(combined["raw_min_chars"], 0)
        self.assertEqual(combined["raw_max_chars"], 10)
        self.assertEqual(combined["normalized_min_chars"], 0)
        self.assertEqual(combined["normalized_max_chars"], 10)
        self.assertEqual(combined["changed_samples"], 1)


class PackagedDefaultsTests(unittest.TestCase):
    def test_default_paths_point_inside_spamclassifier(self):
        expected_root = Path(__file__).resolve().parents[2]
        self.assertEqual(PROJECT_ROOT, expected_root)
        self.assertEqual(PROJECT_ROOT.name, "spamclassifier")
        self.assertEqual(DEFAULT_ZH, PROJECT_ROOT / "datasets" / "chinese.txt")
        self.assertEqual(DEFAULT_EN, PROJECT_ROOT / "datasets" / "english.txt")
        self.assertEqual(
            DEFAULT_OUT_DIR, Path(__file__).resolve().parent / "normalized"
        )
        self.assertTrue(DEFAULT_ZH.is_file())
        self.assertTrue(DEFAULT_EN.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
