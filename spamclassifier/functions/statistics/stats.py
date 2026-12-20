"""逐样本归一化与运行统计。
本模块从相邻的 ``normalization`` 函数目录中导入现有的 :func:`normalize`。
它不会复制或修改该函数
此处不进行分词、停用词移除、去重、切分或模型训练。
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

_NORMALIZER_DIR = Path(__file__).resolve().parent.parent / "normalization"
if str(_NORMALIZER_DIR) not in sys.path:
    sys.path.insert(0, str(_NORMALIZER_DIR))

from normalize import normalize  # noqa: E402

__all__ = [
    "NORMAL_LABELS",
    "SPAM_LABELS",
    "NormalizedSample",
    "SampleFormatError",
    "parse_sample",
    "DatasetStatistics",
    "process_samples",
]

NORMAL_LABELS = frozenset({"0", "ham"})
SPAM_LABELS = frozenset({"1", "spam"})


class SampleFormatError(ValueError):
    """Raised when a raw labeled sample does not follow the agreed format."""


class NormalizedSample(NamedTuple):
    """One processed sample: the normal/spam flag plus normalized text."""

    is_normal: bool
    text: str


def parse_sample(raw_sample: str) -> tuple[bool, str]:
    """拆分一个 ``label<TAB>text`` 样本并统一其标签含义。
    """
    if not isinstance(raw_sample, str):
        raise TypeError(
            f"a raw sample must be a single str, got {type(raw_sample).__name__}"
        )

    label, tab, text = raw_sample.partition("\t")
    if not tab:
        raise SampleFormatError("expected '<label><TAB><text>' but no TAB was found")
    if label in NORMAL_LABELS:
        return True, text
    if label in SPAM_LABELS:
        return False, text

    allowed = ", ".join(sorted(NORMAL_LABELS | SPAM_LABELS))
    raise SampleFormatError(f"unknown label {label!r}; expected one of: {allowed}")


class DatasetStatistics:
    """ 逐个原始样本累计归一化结果。
    """

    __slots__ = (
        "drop_empty",
        "_total_samples",
        "_emitted_samples",
        "_normal_samples",
        "_spam_samples",
        "_changed_samples",
        "_empty_raw_samples",
        "_empty_normalized_samples",
        "_dropped_empty_samples",
        "_raw_total_chars",
        "_normalized_total_chars",
        "_raw_min_chars",
        "_raw_max_chars",
        "_normalized_min_chars",
        "_normalized_max_chars",
    )

    def __init__(self, *, drop_empty: bool = False) -> None:
        if not isinstance(drop_empty, bool):
            raise TypeError("drop_empty must be a bool")
        self.drop_empty = drop_empty
        self._total_samples = 0
        self._emitted_samples = 0
        self._normal_samples = 0
        self._spam_samples = 0
        self._changed_samples = 0
        self._empty_raw_samples = 0
        self._empty_normalized_samples = 0
        self._dropped_empty_samples = 0
        self._raw_total_chars = 0
        self._normalized_total_chars = 0
        self._raw_min_chars: int | None = None
        self._raw_max_chars: int | None = None
        self._normalized_min_chars: int | None = None
        self._normalized_max_chars: int | None = None

    def add_sample(self, raw_sample: str) -> NormalizedSample | None:
        """Parse, normalize and count one raw sample.

        Returns the merged ``NormalizedSample(is_normal, normalized_text)``.
        Returns ``None`` only when ``drop_empty=True`` and the normalized text
        is empty.  Use :meth:`summary` to get a snapshot of the running
        statistics at any point.
        """
        is_normal, raw_text = parse_sample(raw_sample)
        normalized_text = normalize(raw_text)  # sibling normalization function

        raw_length = len(raw_text)
        normalized_length = len(normalized_text)

        self._total_samples += 1
        if is_normal:
            self._normal_samples += 1
        else:
            self._spam_samples += 1

        if raw_text != normalized_text:
            self._changed_samples += 1
        if raw_text == "":
            self._empty_raw_samples += 1
        if normalized_text == "":
            self._empty_normalized_samples += 1

        self._raw_total_chars += raw_length
        self._normalized_total_chars += normalized_length
        if self._raw_min_chars is None or raw_length < self._raw_min_chars:
            self._raw_min_chars = raw_length
        if self._raw_max_chars is None or raw_length > self._raw_max_chars:
            self._raw_max_chars = raw_length
        if (
            self._normalized_min_chars is None
            or normalized_length < self._normalized_min_chars
        ):
            self._normalized_min_chars = normalized_length
        if (
            self._normalized_max_chars is None
            or normalized_length > self._normalized_max_chars
        ):
            self._normalized_max_chars = normalized_length

        if self.drop_empty and normalized_text == "":
            self._dropped_empty_samples += 1
            return None

        self._emitted_samples += 1
        return NormalizedSample(is_normal=is_normal, text=normalized_text)

    def summary(self) -> dict[str, int | float | None]:
        """Return a JSON-serializable snapshot of the running statistics."""
        total = self._total_samples

        def mean(total_chars: int) -> float | None:
            if total == 0:
                return None
            return round(total_chars / total, 2)

        return {
            "total_samples": total,
            "emitted_samples": self._emitted_samples,
            "normal_samples": self._normal_samples,
            "spam_samples": self._spam_samples,
            "changed_samples": self._changed_samples,
            "empty_raw_samples": self._empty_raw_samples,
            "empty_normalized_samples": self._empty_normalized_samples,
            "dropped_empty_samples": self._dropped_empty_samples,
            "raw_total_chars": self._raw_total_chars,
            "normalized_total_chars": self._normalized_total_chars,
            "raw_mean_chars": mean(self._raw_total_chars),
            "normalized_mean_chars": mean(self._normalized_total_chars),
            "raw_min_chars": self._raw_min_chars,
            "raw_max_chars": self._raw_max_chars,
            "normalized_min_chars": self._normalized_min_chars,
            "normalized_max_chars": self._normalized_max_chars,
        }


def process_samples(
    samples: Iterable[str], *, drop_empty: bool = False
) -> tuple[list[NormalizedSample], dict[str, int | float | None]]:
    """归一化一个由原始带标签样本组成的可迭代对象，并返回统计结果。
    """
    if isinstance(samples, str):
        raise TypeError(
            "process_samples() expects an iterable of raw labeled samples, "
            "not a single str; wrap one sample as [raw_sample]"
        )

    accumulator = DatasetStatistics(drop_empty=drop_empty)
    normalized: list[NormalizedSample] = []
    for raw_sample in samples:
        sample = accumulator.add_sample(raw_sample)
        if sample is not None:
            normalized.append(sample)
    return normalized, accumulator.summary()
