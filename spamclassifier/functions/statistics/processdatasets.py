#!/usr/bin/env python3
"""归一化两个带标签的 SMS 语料库，并写出简单的已处理 CSV 文件。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from stats import (
    DatasetStatistics,
    NormalizedSample,
    SampleFormatError,
)

SCRIPT_DIR = Path(__file__).resolve().parent
# statistics -> functions -> spamclassifier
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_ZH = PROJECT_ROOT / "datasets" / "chinese.txt"
DEFAULT_EN = PROJECT_ROOT / "datasets" / "english.txt"
DEFAULT_OUT_DIR = SCRIPT_DIR / "normalized"

CSV_COLUMNS = ("is_normal", "text")

COUNT_KEYS = (
    "total_samples",
    "emitted_samples",
    "normal_samples",
    "spam_samples",
    "changed_samples",
    "empty_raw_samples",
    "empty_normalized_samples",
    "dropped_empty_samples",
    "raw_total_chars",
    "normalized_total_chars",
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_labeled_lines(path: Path) -> tuple[list[str], str]:
    """返回数据集文件的原始样本行以及 SHA-256 哈希值。
    """
    data = path.read_bytes()
    content = data.decode("utf-8-sig")
    lines = content.split("\n")
    while lines and lines[-1] == "":
        lines.pop()
    lines = [line[:-1] if line.endswith("\r") else line for line in lines]
    return lines, _sha256(data)


def write_normalized_csv(
    output_path: Path, samples: Iterable[NormalizedSample]
) -> None:
    """Write ``is_normal,text`` rows as UTF-8-with-BOM CSV (LF endings)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for sample in samples:
            writer.writerow((1 if sample.is_normal else 0, sample.text))


def process_file(
    input_path: Path, output_path: Path, *, drop_empty: bool = False
) -> dict:
    """处理一个数据集文件，写出其归一化后的 CSV，并返回其统计结果。
    """
    lines, input_sha256 = read_labeled_lines(input_path)
    accumulator = DatasetStatistics(drop_empty=drop_empty)
    samples: list[NormalizedSample] = []

    for line_number, raw_sample in enumerate(lines, start=1):
        try:
            sample = accumulator.add_sample(raw_sample)
        except SampleFormatError as exc:
            raise SampleFormatError(
                f"{input_path.name}: line {line_number}: {exc}"
            ) from exc
        if sample is not None:
            samples.append(sample)

    write_normalized_csv(output_path, samples)
    return {
        "source_file": input_path.name,
        "output_file": output_path.name,
        "source_sha256": input_sha256,
        "output_sha256": _sha256(output_path.read_bytes()),
        "statistics": accumulator.summary(),
    }


def combine_statistics(statistics: Iterable[dict]) -> dict[str, int | float | None]:
    """Sum several statistics snapshots and recompute the derived values."""
    snapshots = list(statistics)
    combined: dict[str, int | float | None] = {
        key: sum(int(snapshot[key]) for snapshot in snapshots) for key in COUNT_KEYS
    }

    total = int(combined["total_samples"])
    raw_total = int(combined["raw_total_chars"])
    normalized_total = int(combined["normalized_total_chars"])
    combined["raw_mean_chars"] = round(raw_total / total, 2) if total else None
    combined["normalized_mean_chars"] = (
        round(normalized_total / total, 2) if total else None
    )

    for key in (
        "raw_min_chars",
        "raw_max_chars",
        "normalized_min_chars",
        "normalized_max_chars",
    ):
        values = [
            snapshot[key]
            for snapshot in snapshots
            if snapshot.get(key) is not None
        ]
        combined[key] = (min(values) if key.endswith("min_chars") else max(values)) if values else None

    return combined


def render_summary_markdown(report: dict) -> str:
    """Render the statistics report as readable Markdown."""
    datasets = report["datasets"]
    zh, en, total = datasets["zh"], datasets["en"], report["total"]
    drop_empty = report["options"]["drop_empty"]

    rows = [
        ("total_samples", "成功解析的输入样本"),
        ("emitted_samples", "写入 CSV 的样本"),
        ("normal_samples", "正常 / ham（`is_normal=1`）"),
        ("spam_samples", "垃圾邮件 / spam（`is_normal=0`）"),
        ("changed_samples", "原始文本 ≠ 归一化文本的样本"),
        ("empty_raw_samples", "原始文本本身为空"),
        ("empty_normalized_samples", "归一化后文本为空"),
        ("dropped_empty_samples", "因 `--drop-empty` 过滤的样本"),
        ("raw_total_chars", "原始文本总字符数"),
        ("normalized_total_chars", "归一化后文本总字符数"),
        ("raw_mean_chars", "原始平均字符数"),
        ("normalized_mean_chars", "归一化后平均字符数"),
        ("raw_min_chars", "原始最短文本字符数"),
        ("raw_max_chars", "原始最长文本字符数"),
        ("normalized_min_chars", "归一化后最短文本字符数"),
        ("normalized_max_chars", "归一化后最长文本字符数"),
    ]

    def fmt(value: object) -> str:
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:,.2f}"
        return f"{int(value):,}"

    lines = [
        "# 归一化数据集与统计报告",
        "",
        "本报告由 `processdatasets.py` 自动生成。它通过 `stats.py` 中的 `DatasetStatistics`",
        "逐条处理样本，并导入 `functions/normalization/normalize.py` 中的 `normalize()`；没有修改原始数据。",
        "",
        "## 输出约定",
        "",
        "- 输出 CSV 列为 `is_normal,text`：`is_normal` 为 `1` 表示正常，为 `0` 表示垃圾邮件。",
        "- 两套原始标签统一为同一含义：中文 `0` 与英文 `ham` → `1`；中文 `1` 与英文 `spam` → `0`。",
        "  因此该列表示“是否正常”的布尔值，不是原始中文标签的数字照抄。",
        "- CSV 使用带 BOM 的 UTF-8、LF 换行，标准 CSV 引号转义；逗号、双引号等内容完整保留。",
        "- 每条记录只保留 `is_normal` 和归一化后的 `text` 两列，不把原始文本混入 CSV。",
        "- 本步骤只做解析、标签统一、归一化、合并字段和统计；没有去重，也没有划分数据集。",
        "",
        "## 本次输出文件",
        "",
        "默认输出到 `functions/statistics/normalized/`（可用 `--out-dir` 修改）；以下为输出文件名。",
        "",
        "| 数据集 | 原始文件 | 归一化后的 CSV 文件 | CSV 样本数 |",
        "|---|---|---|---:|",
        f"| 中文 | `{zh['source_file']}` | `{zh['output_file']}` | {fmt(zh['statistics']['emitted_samples'])} |",
        f"| 英文 | `{en['source_file']}` | `{en['output_file']}` | {fmt(en['statistics']['emitted_samples'])} |",
        "",
        "原始文件与输出文件的完整 SHA-256 记录在 `summary.json` 中。",
        "",
        "## 统计结果",
        "",
        "| 指标 | 中文数据集 | 英文数据集 | 合计 |",
        "|---|---:|---:|---:|",
    ]
    for key, label in rows:
        lines.append(
            f"| {label} | {fmt(zh['statistics'][key])} | "
            f"{fmt(en['statistics'][key])} | {fmt(total[key])} |"
        )

    lines += [
        "",
        "## 说明",
        "",
        f"- 中文数据集中有 {fmt(zh['statistics']['empty_raw_samples'])} 条原始文本本身为空；"
        f"归一化后两个数据集共有 {fmt(total['empty_normalized_samples'])} 条空文本。",
        (
            "- 本次启用了 `--drop-empty`：以上空文本没有写入 CSV，因此“写入 CSV 的样本”少于“成功解析的输入样本”；"
            "统计中的标签及字符长度指标仍按全部成功解析输入计算。"
            if drop_empty
            else "- 本次未启用 `--drop-empty`：空文本仍保留在归一化 CSV 中，"
            "没有静默删除。若后续模型训练阶段决定过滤空样本，可显式加 `--drop-empty` 重新生成。"
        ),
        "- `changed_samples` 比较的是归一化前后的文本，不包含标签原始写法；"
        "“正常/垃圾”计数按统一后的 `is_normal` 语义统计。",
        "- 重复样本仍全部保留在本文件中；去重、标签冲突处理和训练/验证/测试划分不属于本次统计函数的范围。",
        "",
    ]
    return "\n".join(lines)


def _write_text_lf(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zh", type=Path, default=DEFAULT_ZH, help="Chinese raw dataset")
    parser.add_argument("--en", type=Path, default=DEFAULT_EN, help="English raw dataset")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="directory for normalized CSV files (default: functions/statistics/normalized)",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=SCRIPT_DIR,
        help="directory for summary.json and summary.md (default: functions/statistics)",
    )
    parser.add_argument(
        "--drop-empty",
        action="store_true",
        help="omit samples whose normalized text is empty from the CSV (default: keep them)",
    )
    args = parser.parse_args(argv)

    for label, path in (("zh", args.zh), ("en", args.en)):
        if not path.is_file():
            parser.error(f"{label} dataset not found: {path}")

    results = {
        "zh": process_file(
            args.zh, args.out_dir / "chinese.csv", drop_empty=args.drop_empty
        ),
        "en": process_file(
            args.en, args.out_dir / "english.csv", drop_empty=args.drop_empty
        ),
    }
    report = {
        "description": (
            "Labeled SMS normalization with functions/normalization/normalize.py; "
            "no deduplication or splitting."
        ),
        "options": {"drop_empty": args.drop_empty},
        "csv_format": {
            "columns": list(CSV_COLUMNS),
            "is_normal_values": {"1": "normal/ham", "0": "spam"},
            "encoding": "utf-8-sig",
            "line_terminator": "LF",
        },
        "datasets": results,
        "total": combine_statistics(
            item["statistics"] for item in results.values()
        ),
    }

    args.report_dir.mkdir(parents=True, exist_ok=True)
    _write_text_lf(
        args.report_dir / "summary.json",
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
    )
    _write_text_lf(
        args.report_dir / "summary.md", render_summary_markdown(report)
    )

    for key, result in results.items():
        stats = result["statistics"]
        print(
            f"[{key}] parsed={stats['total_samples']} emitted={stats['emitted_samples']} "
            f"normal={stats['normal_samples']} spam={stats['spam_samples']} "
            f"changed={stats['changed_samples']} empty={stats['empty_normalized_samples']}"
        )
    print(f"CSV files: {args.out_dir}")
    print(f"Reports:   {args.report_dir / 'summary.json'}, {args.report_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
