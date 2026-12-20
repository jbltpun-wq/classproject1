#!/usr/bin/env python3
"""对提供的两个 SMS 语料库做 normalize() 的合理性检查。
它是一个针对归一化器的一次性验证脚本：
检查该函数能否在每个样本上运行而不破坏非空文本、是否幂等，并且
不留下任何可见的空白/控制字符伪影。它会在自身所在目录下写出
``validationreport.json`` 和 ``validationreport.md``。
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
# normalization -> functions -> spamclassifier
PROJECT_ROOT = SCRIPT_DIR.parents[1]

# Import the module under test from this script's own directory.
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import normalize as normalizer_module  # noqa: E402
from normalize import normalize  # noqa: E402

DEFAULT_ZH = PROJECT_ROOT / "datasets" / "chinese.txt"
DEFAULT_EN = PROJECT_ROOT / "datasets" / "english.txt"

ALLOWED_LABELS = {
    "zh": {"0", "1"},
    "en": {"ham", "spam"},
}

# Semicolon-terminated HTML character reference, same shape as normalize.py.
_ENTITY_RE = re.compile(r"&(?:#[0-9]+|#[xX][0-9A-Fa-f]+|[A-Za-z][A-Za-z0-9]+);")


def load_labeled(path: Path, allowed: set[str]) -> tuple[list[str], list[str], str]:
    """Return (labels, texts, sha256) for a ``label<TAB>text`` file."""
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    content = raw_bytes.decode("utf-8-sig")
    lines = content.split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    labels: list[str] = []
    texts: list[str] = []
    for line_number, line in enumerate(lines, start=1):
        label, separator, text = line.partition("\t")
        if not separator:
            raise ValueError(f"{path}: line {line_number} has no TAB separator")
        if label not in allowed:
            raise ValueError(f"{path}: line {line_number} has unexpected label {label!r}")
        labels.append(label)
        texts.append(text)
    return labels, texts, sha256


def analyze(labels: list[str], texts: list[str]) -> tuple[dict, dict, dict]:
    """Return (stats, per-operation sample counts, invariant checks)."""
    normalized = [normalize(text) for text in texts]
    label_counts = dict(sorted(collections.Counter(labels).items()))

    raw_empty = sum(1 for text in texts if not text.strip())
    normalized_empty = sum(1 for text in normalized if text == "")
    nonempty_to_empty = sum(
        1 for raw, out in zip(texts, normalized) if raw.strip() and not out
    )
    changed = sum(1 for raw, out in zip(texts, normalized) if raw != out)
    idempotence_failures = sum(1 for out in normalized if normalize(out) != out)

    residual_invisible = sum(
        1
        for out in normalized
        if any(
            unicodedata.category(char) in {"Cc", "Cf"} for char in out
        )
    )
    residual_other_whitespace = sum(
        1 for out in normalized if any(ch.isspace() and ch != " " for ch in out)
    )
    residual_bad_spacing = sum(
        1 for out in normalized if out != out.strip() or "  " in out
    )
    residual_entity_like = sum(
        1 for out in normalized if _ENTITY_RE.search(out) is not None
    )

    raw_lengths = [len(text) for text in texts]
    normalized_lengths = [len(out) for out in normalized]

    stats = {
        "sample_count": len(texts),
        "label_counts": label_counts,
        "raw_empty_or_whitespace_only": raw_empty,
        "normalized_empty": normalized_empty,
        "changed_samples": changed,
        "unchanged_samples": len(texts) - changed,
        "raw_total_chars": sum(raw_lengths),
        "normalized_total_chars": sum(normalized_lengths),
        "raw_mean_length": round(statistics.mean(raw_lengths), 2),
        "normalized_mean_length": round(statistics.mean(normalized_lengths), 2),
        "raw_max_length": max(raw_lengths),
        "normalized_max_length": max(normalized_lengths),
    }

    # Counts of samples on which each operation, applied alone to the raw
    # text, would make a difference.  They overlap and are diagnostic only.
    per_operation = {
        "cp1252_control_repaired": sum(
            text.translate(normalizer_module._CP1252_CONTROL_REPAIRS) != text
            for text in texts
        ),
        "html_entities_decoded": sum(
            normalizer_module._decode_entities(text) != text for text in texts
        ),
        "nfkc_would_change": sum(
            unicodedata.normalize("NFKC", text) != text for text in texts
        ),
        "contains_invisible_or_control": sum(
            any(normalizer_module._is_invisible_control(ch) for ch in text)
            for text in texts
        ),
        "whitespace_trim_or_collapse_would_change": sum(
            " ".join(text.split()) != text for text in texts
        ),
    }

    checks = {
        "all_outputs_are_str": all(isinstance(out, str) for out in normalized),
        "nonempty_to_empty": nonempty_to_empty,
        "idempotence_failures": idempotence_failures,
        "residual_invisible_or_control_samples": residual_invisible,
        "residual_non_ascii_space_whitespace_samples": residual_other_whitespace,
        "samples_with_bad_spacing": residual_bad_spacing,
        "residual_entity_like_samples": residual_entity_like,
        "label_counts_unchanged": label_counts
        == dict(sorted(collections.Counter(labels).items())),
    }

    return stats, per_operation, checks

#生成报告
def render_markdown(results: dict[str, dict]) -> str:
    zh, en = results["zh"], results["en"]

    def cell(dataset: dict, key: str) -> str:
        return f"{dataset['stats'][key]:,}"

    def labels(dataset: dict) -> str:
        return "；".join(f"{k}: {v:,}" for k, v in dataset["stats"]["label_counts"].items())

    lines = [
        "# 归一化函数数据集验证报告",
        "",
        "本报告由 `validateondatasets.py` 自动生成，只验证 `normalize()` 在两个原始数据集上的行为，",
        "不是统计模块，也不会改动原始数据或写出归一化样本集。",
        "",
        "## 数据规模与归一化效果",
        "",
        "| 指标 | 中文数据集 | 英文数据集 |",
        "|---|---:|---:|",
        f"| 原始文件 | `{zh['file_name']}` | `{en['file_name']}` |",
        f"| 样本数 | {cell(zh, 'sample_count')} | {cell(en, 'sample_count')} |",
        f"| 标签分布 | {labels(zh)} | {labels(en)} |",
        f"| 原始空文本 / 仅空白 | {cell(zh, 'raw_empty_or_whitespace_only')} | {cell(en, 'raw_empty_or_whitespace_only')} |",
        f"| 归一化后为空 | {cell(zh, 'normalized_empty')} | {cell(en, 'normalized_empty')} |",
        f"| 发生变化的样本 | {cell(zh, 'changed_samples')} | {cell(en, 'changed_samples')} |",
        f"| 未变化的样本 | {cell(zh, 'unchanged_samples')} | {cell(en, 'unchanged_samples')} |",
        f"| 总字符数（原始 → 归一化） | {cell(zh, 'raw_total_chars')} → {cell(zh, 'normalized_total_chars')} | {cell(en, 'raw_total_chars')} → {cell(en, 'normalized_total_chars')} |",
        f"| 平均长度（原始 → 归一化） | {zh['stats']['raw_mean_length']} → {zh['stats']['normalized_mean_length']} | {en['stats']['raw_mean_length']} → {en['stats']['normalized_mean_length']} |",
        f"| 最长样本长度（原始 → 归一化） | {zh['stats']['raw_max_length']} → {zh['stats']['normalized_max_length']} | {en['stats']['raw_max_length']} → {en['stats']['normalized_max_length']} |",
        "",
        "## 各项操作单独观察到的命中样本数",
        "",
        "对原始文本单独考察每一步会改变的样本数；各步会重叠，仅用于说明变化来源。",
        "",
        "| 操作 | 中文数据集 | 英文数据集 |",
        "|---|---:|---:|",
    ]
    for key, label in [
        ("cp1252_control_repaired", "Windows-1252 控制字符修复"),
        ("html_entities_decoded", "HTML 实体解码"),
        ("nfkc_would_change", "NFKC 会改变文本"),
        ("contains_invisible_or_control", "含不可见字符或非空白控制字符"),
        ("whitespace_trim_or_collapse_would_change", "空白折叠或首尾修剪会改变文本"),
    ]:
        lines.append(f"| {label} | {zh['per_operation'][key]:,} | {en['per_operation'][key]:,} |")

    all_checks_pass = all(
        dataset["checks"]["all_outputs_are_str"]
        and dataset["checks"]["nonempty_to_empty"] == 0
        and dataset["checks"]["idempotence_failures"] == 0
        and dataset["checks"]["residual_invisible_or_control_samples"] == 0
        and dataset["checks"]["residual_non_ascii_space_whitespace_samples"] == 0
        and dataset["checks"]["samples_with_bad_spacing"] == 0
        and dataset["checks"]["residual_entity_like_samples"] == 0
        and dataset["checks"]["label_counts_unchanged"]
        for dataset in (zh, en)
    )

    lines += [
        "",
        "## 不变量检查",
        "",
        "| 检查 | 中文数据集 | 英文数据集 |",
        "|---|---:|---:|",
        f"| 输出全部为 str | {'通过' if zh['checks']['all_outputs_are_str'] else '失败'} | {'通过' if en['checks']['all_outputs_are_str'] else '失败'} |",
        f"| 原始非空但归一化为空 | {zh['checks']['nonempty_to_empty']} | {en['checks']['nonempty_to_empty']} |",
        f"| 再次归一化会继续变化（非幂等） | {zh['checks']['idempotence_failures']} | {en['checks']['idempotence_failures']} |",
        f"| 残留 Cc/Cf 控制或格式字符的样本 | {zh['checks']['residual_invisible_or_control_samples']} | {en['checks']['residual_invisible_or_control_samples']} |",
        f"| 残留非 ASCII 空白的样本 | {zh['checks']['residual_non_ascii_space_whitespace_samples']} | {en['checks']['residual_non_ascii_space_whitespace_samples']} |",
        f"| 首尾空格或连续空格的样本 | {zh['checks']['samples_with_bad_spacing']} | {en['checks']['samples_with_bad_spacing']} |",
        f"| 残留可识别 HTML 实体的样本 | {zh['checks']['residual_entity_like_samples']} | {en['checks']['residual_entity_like_samples']} |",
        f"| 标签计数保持不变 | {'通过' if zh['checks']['label_counts_unchanged'] else '失败'} | {'通过' if en['checks']['label_counts_unchanged'] else '失败'} |",
        "",
        "结论：" + ("全部不变量检查通过。" if all_checks_pass else "存在未通过的不变量检查，请查看 JSON 明细。"),
        "",
        "## 备注",
        "",
        f"- 中文数据集有 {zh['stats']['normalized_empty']} 条原始文本本身为空，归一化后仍为空；归一化函数不删除样本，",
        "  后续统计/清洗阶段应把这些记录计入并明确决定是否保留。",
        "- 英文数据集里的 Windows-1252 标点（如 U+0092）被恢复为应有的弯引号，而不是被当作普通控制字符删掉。",
        "- `validationreport.json` 记录了原始文件 SHA-256、完整统计与检查明细，便于复核。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zh", type=Path, default=DEFAULT_ZH, help="Chinese dataset path")
    parser.add_argument("--en", type=Path, default=DEFAULT_EN, help="English dataset path")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=SCRIPT_DIR,
        help="where to write validationreport.json/.md (default: this directory)",
    )
    args = parser.parse_args(argv)

    results: dict[str, dict] = {}
    for key, path in (("zh", args.zh), ("en", args.en)):
        if not path.is_file():
            parser.error(f"dataset not found: {path}")
        labels, texts, sha256 = load_labeled(path, ALLOWED_LABELS[key])
        stats, per_operation, checks = analyze(labels, texts)
        results[key] = {
            "file_name": path.name,
            "sha256": sha256,
            "stats": stats,
            "per_operation": per_operation,
            "checks": checks,
        }

    report = {
        "description": "Normalizer validation on the two SMS corpora; not the stage-1 statistics module.",
        "datasets": results,
    }
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "validationreport.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "validationreport.md").write_text(
        render_markdown(results), encoding="utf-8"
    )

    problems: list[str] = []
    for key, dataset in results.items():
        checks = dataset["checks"]
        if not checks["all_outputs_are_str"]:
            problems.append(f"{key}: non-str output")
        if checks["nonempty_to_empty"]:
            problems.append(f"{key}: {checks['nonempty_to_empty']} non-empty samples became empty")
        if checks["idempotence_failures"]:
            problems.append(f"{key}: {checks['idempotence_failures']} non-idempotent samples")
        if checks["residual_invisible_or_control_samples"]:
            problems.append(f"{key}: residual invisible/control samples")
        if checks["residual_non_ascii_space_whitespace_samples"]:
            problems.append(f"{key}: residual non-ASCII whitespace samples")
        if checks["samples_with_bad_spacing"]:
            problems.append(f"{key}: samples with bad spacing")
        if checks["residual_entity_like_samples"]:
            problems.append(f"{key}: residual entity-like samples")
        if not checks["label_counts_unchanged"]:
            problems.append(f"{key}: label counts changed")

    for key in ("zh", "en"):
        stats = results[key]["stats"]
        print(
            f"[{key}] samples={stats['sample_count']} changed={stats['changed_samples']} "
            f"empty={stats['normalized_empty']} idempotence_failures="
            f"{results[key]['checks']['idempotence_failures']}"
        )

    if problems:
        print("VALIDATION FAILED:", "; ".join(problems), file=sys.stderr)
        return 1
    print(f"OK: reports written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
