"""（第1阶段）。
公共 API 是 :func:normalize，它接收一个完整文本（str）并返回一个归一化后的文本（str）。
它不会进行分词，不会移除标点符号、URL、电话号码或数字，并且默认不会转换为小写。
设计说明
仅使用 Python 标准库，因此结果不依赖第三方的“文本清洗”包。
这些转换是确定性的且无状态的：相同的输入总是产生相同的输出，并且不从数据中学习任何统计信息。
对 normalize 自身的输出再次运行 normalize 不会产生任何变化（幂等性），因此归一化后的 CSV 可以安全地再次通过该流程。
"""

from __future__ import annotations

import html
import re
import unicodedata

__all__ = ["normalize"]

"""英文 SMSSpamCollection 文件是 UTF-8 编码的，但包含五个 C1 控制字符
它们实际上是 Windows-1252 标点符号（例如 "don\x92t"）
"""
#映射字典，将控制字符转换成正常的字符
_CP1252_CONTROL_REPAIRS = str.maketrans(
    {
        "\u0091": "\u2018",  # -> left single quotation mark
        "\u0092": "\u2019",  # -> right single quotation mark / apostrophe
        "\u0093": "\u201c",  # -> left double quotation mark
        "\u0094": "\u201d",  # -> right double quotation mark
        "\u0096": "\u2013",  # -> en dash
    }
)

#正则表达式，用来匹配 HTML/XML 字符实体
_ENTITY_RE = re.compile(r"&(?:#[0-9]+|#[xX][0-9A-Fa-f]+|[A-Za-z][A-Za-z0-9]+);")

#匹配 HTML/XML 字符实体循环次数
_MAX_ENTITY_ROUNDS = 32


def _decode_entities_once(text: str) -> str:
    """Decode one layer of well-formed HTML character references."""
    return _ENTITY_RE.sub(lambda match: html.unescape(match.group(0)), text)


def _decode_entities(text: str) -> str:
    """Decode HTML character references repeatedly until stable."""
    for _ in range(_MAX_ENTITY_ROUNDS):
        decoded = _decode_entities_once(text)
        if decoded == text:
            return text
        text = decoded
    return text


def _is_invisible_control(char: str) -> bool:
    #对格式字符（format characters）和非空白控制字符返回 True

    if char.isspace():
        return False
    category = unicodedata.category(char)
    return category == "Cf" or category == "Cc"


def normalize(text: str, *, casefold: bool = False) -> str:
    """ 
    1. 恢复语料中出现的 Windows-1252 标点伪影。
    2. 解码格式良好的 HTML 字符引用直至稳定
       （``&nbsp;`` -> 空格，``&lt;URL&gt;`` -> ``<URL>``，……）。
    3. 应用 Unicode NFKC（统一全角/兼容形式）。
    4. 丢弃不可见的格式字符和非空白控制字符。
    5. 将每一段连续的 Unicode 空白（换行符、制表符、NBSP、
       表意空格等）折叠为一个 ASCII 空格，并去除两端空白。
    6. 可选地进行 casefold。
    """
    if not isinstance(text, str):
        raise TypeError(
            f"normalize() expects a single str, got {type(text).__name__}; "
            "handle missing CSV fields before calling it"
        )

    if not text:
        return ""


    text = text.translate(_CP1252_CONTROL_REPAIRS)
    text = _decode_entities(text)
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if not _is_invisible_control(ch))
    text = " ".join(text.split())
    if casefold:
        text = text.casefold()

    return text


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise SystemExit('usage: python normalize.py "text to normalize"')
    print(normalize(sys.argv[1]))
