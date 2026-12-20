# 归一化结果统计函数（statistics）

本目录接收原始带标签样本或归一化后的样本，统一标签含义、调用前一目录的 `normalize()`，逐条累计统计并输出归一化 CSV。**没有去重、标签冲突处理、分层或划分**；划分在 `functions/splitting` 中完成。

## 文件

| 文件 | 用途 |
|---|---|
| `stats.py` | 核心实现：`parse_sample`、`DatasetStatistics`、`process_samples`、`NormalizedSample`、`SampleFormatError` |
| `processdatasets.py` | 批量处理两份语料、写中间归一化 CSV 和统计报告的脚本；也提供 `process_file`、`combine_statistics`、`read_labeled_lines` |
| `teststatistics.py` | 30 个单元/集成测试（`unittest`） |
| `normalized/chinese.csv` | 中文全量归一化中间结果，10,973 条（未划分） |
| `normalized/english.csv` | 英文全量归一化中间结果，5,574 条（未划分） |
| `summary.json` | 机器可读统计、标签映射约定、原始与输出 SHA-256 |
| `summary.md` | 可读统计报告 |

`stats.py` 通过相对自身位置寻找 `../normalization/normalize.py` 并导入同一个 `normalize()`，不复制实现、不修改原始语料，也不使用机器相关的绝对路径。

## 连续接收归一化结果并返回统计：示例

```python
from stats import DatasetStatistics, process_samples

acc = DatasetStatistics()  # 有状态累加器，可连续 add_sample

sample = acc.add_sample("0\tＦＲＥＥ&amp; 聊\u200b天")
assert sample.is_normal is True
assert sample.text == "FREE& 聊天"
assert acc.summary()["total_samples"] == 1

next_sample = acc.add_sample("spam\t Buy   NOW ")
assert next_sample.is_normal is False
assert next_sample.text == "Buy NOW"
assert acc.summary()["emitted_samples"] == 2

# 一次性处理一批样本：返回 (NormalizedSample 列表, 统计字典)
normalized, statistics = process_samples([
    "ham\tHello   WORLD",
    "1\t限时&amp;特价！",
])
assert [tuple(item) for item in normalized] == [
    (True, "Hello WORLD"),
    (False, "限时&特价!"),
]
assert (statistics["normal_samples"], statistics["spam_samples"]) == (1, 1)
```

### 接口约定

- `parse_sample(raw_sample: str) -> tuple[bool, str]`：只把**第一个 TAB** 当分隔符。中文 `0` / 英文 `ham` → 正常 `True`；中文 `1` / 英文 `spam` → 垃圾 `False`。缺 TAB、未知标签抛 `SampleFormatError`，非字符串抛 `TypeError`；这一步不归一化。
- `DatasetStatistics(drop_empty=False)`：`add_sample(raw_sample)` 解析并归一化一条，返回 `NormalizedSample(is_normal: bool, text: str)`（可用属性或解包）；`summary()` 返回当前统计快照，后续添加不修改旧快照。坏样本在计数更新前抛错，不污染统计。
- `drop_empty=False` 默认保留空文本；`drop_empty=True` 时归一化为空的结果从返回值/CSV 中省略并返回 `None`。统计中的 `emitted_samples` 与 `dropped_empty_samples` 单独记录过滤情况。
- `process_samples(samples, *, drop_empty=False)` 是一次性便捷封装；`samples` 是原始带标签样本字符串的可迭代对象，不能直接传单个 `str`。

统计字段：

| 字段 | 含义 |
|---|---|
| `total_samples` | 成功解析并加入统计的输入数 |
| `emitted_samples` | 实际返回/写入的样本数 |
| `normal_samples` / `spam_samples` | `is_normal=True` / `False` 的数量 |
| `changed_samples` | 归一化前后文本不同的样本数（不比较标签写法） |
| `empty_raw_samples` / `empty_normalized_samples` | 原始为空 / 归一化后为空的数量 |
| `dropped_empty_samples` | 因 `drop_empty=True` 被省略的样本数 |
| `raw_total_chars` / `normalized_total_chars` | 原始 / 归一化后的总字符数 |
| `raw_mean_chars` / `normalized_mean_chars` | 平均字符数（两位小数；无样本为 `None`） |
| `raw_min_chars`、`raw_max_chars`、`normalized_min_chars`、`normalized_max_chars` | 最短/最长字符数（无样本为 `None`） |

## 批量处理与相对路径

```powershell
# 在 D:\zawu\dsh\task\out\spamclassifier 下
python -X utf8 functions\statistics\processdatasets.py
```

脚本以自身位置定位总文件夹，默认输入为 `datasets/chinese.txt`、`datasets/english.txt`；默认写出：

- `functions/statistics/normalized/chinese.csv`、`functions/statistics/normalized/english.csv`
- `functions/statistics/summary.json`、`functions/statistics/summary.md`

因此无论从哪个目录运行，默认路径都只在 `spamclassifier` 内解析。原始语料只读不改；全部输入成功处理后才写 CSV，解析失败会指出文件名和物理行号，不写半成品。支持 LF/CRLF、UTF-8 BOM。可选参数为 `--zh`、`--en`、`--out-dir`、`--report-dir`、`--drop-empty`；自定义路径只影响本次调用。

### 输出约定与本次结果

两个中间 CSV（以及最终划分 CSV）的列均为 `is_normal,text`：`1` 表示正常，`0` 表示垃圾；中文标签 `0/1` 相对此列是反过来的。文件为带 BOM 的 UTF-8、LF 换行、标准 CSV 引号转义，读取时用 `encoding="utf-8-sig"`。每条只含归一化后的 `is_normal`、`text`，不含原始文本或原始标签。空文本默认保留（合计 44 条），可用 `--drop-empty` 显式过滤。

| 指标 | 中文 | 英文 | 合计 |
|---|---:|---:|---:|
| 输入 / 输出条数 | 10,973 | 5,574 | 16,547 |
| 正常 `is_normal=1` | 3,983 | 4,827 | 8,810 |
| 垃圾 `is_normal=0` | 6,990 | 747 | 7,737 |
| 文本发生变化 | 9,283 | 566 | 9,849 |
| 归一化后为空 | 44 | 0 | 44 |
| 原始 → 归一化总字符数 | 792,273 → 790,610 | 448,586 → 445,755 | 1,240,859 → 1,236,365 |

## 测试

```powershell
# 在总文件夹 spamclassifier 下
$env:PYTHONDONTWRITEBYTECODE = '1'
python -X utf8 -m unittest discover -s functions\statistics -p "test*.py" -v
```

**30 项测试全部通过。** 覆盖中英文标签映射、仅拆第一个 TAB、空文本与内部换行、非法样本不污染计数、连续累加与快照、归一化复用、`drop_empty`、批量处理、CSV 特殊字符往返、BOM/CRLF、哈希与错误行号、合并统计、默认输入输出位于总文件夹内。测试临时目录在 `functions/statistics/testtmp/` 下创建并在结束后自动清理。无第三方依赖。
