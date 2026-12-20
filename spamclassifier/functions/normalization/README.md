# 归一化函数（normalization）

本目录负责**输入一段原始文本，输出低损失的归一化文本**。核心函数不进行分词，不返回词列表，也不删除样本。它只依赖 Python 标准库。

## 文件

| 文件 | 用途 |
|---|---|
| `normalize.py` | 归一化实现；`normalize(text, *, casefold=False)`，也可以直接 `python normalize.py "文本"` 查看效果 |
| `testnormalize.py` | 49 个单元测试（`unittest`） |
| `validateondatasets.py` | 对两份完整语料逐条调用 `normalize()` 做全量验证并写出报告 |
| `validationreport.json` | 机器可读验证明细，含原始文件 SHA-256 |
| `validationreport.md` | 可读验证报告 |

## 接口与示例

```python
from normalize import normalize

text = "你好，世界！\n\n  限时&amp;特价"
assert normalize(text) == "你好,世界! 限时&特价"

# 默认保留大小写；需要统一小写时显式启用
assert normalize("SPAM SPAM") == "SPAM SPAM"
assert normalize("SPAM SPAM", casefold=True) == "spam spam"
```

- 输入必须是一个完整的 `str`，输出也是 `str`；`None`、`bytes`、数字、列表等会抛出 `TypeError`，不做隐式转换。
- 空串或仅空白文本返回空串；函数不删除样本。
- 无状态、确定性、幂等：`normalize(normalize(text)) == normalize(text)`。
- 默认保留大小写、标点、数字、URL、电话号码和 HTML 标签；英文语料里的 Windows-1252 弯引号控制字符会先恢复成应有的标点。

### 处理顺序

1. 恢复英文语料中误存为 C1 控制字符的弯引号、破折号。
2. 反复解码带分号的 HTML 实体直至稳定（不误伤 `?a=1&copy=2` 等查询参数）。
3. Unicode NFKC 统一全角/兼容字符，例如 `ＡＢＣ１２３！` → `ABC123!`。
4. 删除不可见格式字符（`Cf`、零宽字符、BOM 等）及非空白控制字符。
5. 把任意连续 Unicode 空白折叠为一个 ASCII 空格，并去掉首尾空白。
6. 仅在 `casefold=True` 时执行 `str.casefold()`。

这里**不是**破坏性清洗：不删停用词、不做词干提取、不剥离 `<...>` 占位符或类似标签的文本，也不删除标点、URL、电话或表情。

## 默认数据与报告

`validateondatasets.py` 以本文件位置定位总文件夹，默认读取：

- `datasets/chinese.txt`
- `datasets/english.txt`

默认把 `validationreport.json` 与 `validationreport.md` 写回本目录；所有路径都相对于 `spamclassifier` 内部，不依赖当前工作目录，也不引用外部绝对目录。原始语料只读，不会被修改。

```powershell
# 在 D:\zawu\dsh\task\out\spamclassifier 下
python -X utf8 functions\normalization\validateondatasets.py
```

两份语料全量检查通过：输出全部为 `str`，非空文本没有被清空，非幂等样本为 0，残留不可见/控制字符、非 ASCII 空白、错误空格和可识别 HTML 实体均为 0。

| 指标 | 中文 | 英文 |
|---|---:|---:|
| 样本数 | 10,973 | 5,574 |
| 归一化前后发生变化的样本 | 9,283 | 566 |
| 原始就为空的文本 | 44 | 0 |
| 再次归一化仍变化的样本 | 0 | 0 |
| 原始 → 归一化总字符数 | 792,273 → 790,610 | 448,586 → 445,755 |

中文的 44 条空文本是原始数据已有，不是归一化造成的；本函数与后续统计阶段默认都保留它们。

## 测试

```powershell
# 在总文件夹 spamclassifier 下
$env:PYTHONDONTWRITEBYTECODE = '1'
python -X utf8 -m unittest discover -s functions\normalization -p "test*.py" -v
```

**49 项测试全部通过。** 覆盖空文本/仅空白、HTML 实体、URL、电话号码、大小写、`casefold`、中英文标点、Unicode NFKC、零宽/控制字符、Windows-1252 修复、长文本、标签保留、非法输入类型、幂等性等。测试临时文件不会留在交付目录中。
