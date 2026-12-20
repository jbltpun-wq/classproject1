# 去重、随机种子划分与组合流程（splitting）

本目录分三层：

1. `deduplicate_samples()`：通用去重与同 key 异标签冲突处理。
2. `compute_split_counts()`、`split_dataset()`：按记录的随机种子把（默认先去重的）数据集划成训练集、验证集、测试集，默认约 8 : 1 : 1。
3. `prepare_splits()` / `process_dataset_file()` / `pipeline.py`：输入原始数据集 `label<TAB>text`，复用前面的**归一化 → 统计 → 按文本去重 → 划分**，返回内存结果或写出 CSV。

没有重新实现归一化或统计，直接复用 `functions/normalization`、`functions/statistics` 中的函数。

## 文件

| 文件 | 作用 |
|---|---|
| `split.py` | 通用去重、数量计算、三份随机划分；不依赖前两阶段 |
| `pipeline.py` | 内存组合、文件级流水线、命令行启动入口 |
| `testsplit.py` | 37 项单元/集成测试 |
| `splitmanifest.json` | 种子、比例、去重选项与计数、相对路径、各子集统计、空值/标签计数、哈希与重叠审计 |
| `splitreport.md` | 根据 manifest 生成的中文可读划分报告 |

最终六份 CSV 位于总文件夹的 `output/`：

- `output/train/chinese.csv`、`output/train/english.csv`
- `output/validation/chinese.csv`、`output/validation/english.csv`
- `output/test/chinese.csv`、`output/test/english.csv`

## 1. 去重：`deduplicate_samples()`

```python
from split import deduplicate_samples

dedup = deduplicate_samples(
    samples,
    key=...,                 # 可选：什么算“同一个 key”；默认用样本自身
    label=...,               # 可选：标签函数；只有同 key 标签不同才算冲突
    conflict_policy="drop",  # 默认整组丢弃冲突；"first" 只留首次出现的一条
)
dedup.samples              # list：按原始顺序保留的样本
dedup.statistics           # DeduplicationStats 计数
```

- `samples` 可为列表、元组、生成器等任意可迭代对象；不修改输入。单个字符串或字节串会被拒绝。
- 非冲突重复组只保留最先出现的样本。若同一个 key 的标签都相同，后面的副本被忽略。
- `label` 省略时不检测标签冲突；同一 key 下保留第一条。
- 支持可哈希的 key 快速分组；对列表、字典等不可哈希 key 自动改用相等比较。
- key 相等按 Python 的相等语义（例如 `1`、`True` 可能被视为同一 key；需要严格类型或大小写规则时请自己设计 key）。若 key 相等但不可哈希，效率会下降。
- `conflict_policy="drop"` 时，冲突组整组不留；`"first"` 保留首次出现样本的原标签，**不会合并或“投票修复”标签**。

`DeduplicationStats` 字段：

| 字段 | 含义 |
|---|---|
| `enabled` | 是否实际启用了去重 |
| `input_count` | 进入去重步骤的条数 |
| `unique_count` | 不同 key 的种数（未启用去重时等于输入条数） |
| `duplicate_count` | 多余重复行数 = 输入条数 - 唯一 key 种数 |
| `conflicting_group_count` | 同 key 出现不同标签的组数（检测到即计，不受策略影响） |
| `conflict_dropped_count` | `drop` 策略下整组丢弃的 key 种数，不是行数；`first` 或无检测时为 0 |
| `retained_count` | 去重后交给划分的条数 |

**给归一化样本用时要显式传 `key` 和 `label`**：`NormalizedSample` 的相等性同时比较标签与文本。`prepare_splits()` 已自动使用 `key=lambda s: s.text, label=lambda s: s.is_normal`；自己直接调 `split_dataset(normalized_samples)` 时不要忘记这两个函数，否则不同标签的同文样本不会被当作冲突。

## 2. 数量与通用划分：`compute_split_counts()`、`split_dataset()`

```python
from split import compute_split_counts, split_dataset

compute_split_counts(100)
# (80, 10, 10)：(训练数, 验证数, 测试数)

result = split_dataset(samples)   # 默认先去重，再按 seed=42、各 10% 划分

result.train          # list：训练集，元素为去重保留的原对象
result.validation     # list：验证集
result.test           # list：测试集
result.seed           # 本次实际使用的随机种子
result.validation_ratio
result.test_ratio
result.deduplication  # DeduplicationStats：这次真实生效的计数
```

`split_dataset()` 的参数（除 `samples` 外均为关键字参数）：

| 参数 | 默认 | 含义 |
|---|---|---|
| `seed` | `42` | 任意整数（拒绝布尔值）；记录在 `result.seed` 与 manifest |
| `validation_ratio` | `0.1` | 请求的验证集比例，严格在 0 到 1 之间 |
| `test_ratio` | `0.1` | 请求的测试集比例，严格在 0 到 1 之间；两比例之和须小于 1 |
| `deduplicate` | `True` | 是否先去重 |
| `key` | `None` | 去重 key 函数；省略时按样本整体相等去重 |
| `label` | `None` | 标签函数；仅 `key` 相同且标签不同才算冲突 |
| `conflict_policy` | `"drop"` | `"drop"` 整组丢弃或 `"first"` 只留首次出现样本；仅启用去重时有意义 |

- `samples` 可为列表、元组、生成器等；不修改输入；单个字符串会被拒绝。空输入返回三个空列表；去重后少于 3 条时抛 `ValueError`，因为三份非空无法同时保证。
- 通用对象默认“样本整体相等”算重复。需要按某个字段去重或检测标签冲突时必须自己传 `key`/`label`；`split_dataset()` 不会猜哪个字段是文本或标签。
- `deduplicate=False` 保留所有进入划分的样本，返回统计 `enabled=False`。
- 每次创建独立的 `random.Random(seed)`，不读取、不改变全局随机状态。相同输入、种子、设置得到相同三份列表及其顺序；不同种子通常改变归属。
- 三个结果保存的是去重保留的原对象，之间互不共享；不按标签分层。

### 种子和取整怎样生效

对去重后容量 `n >= 3` 的数据集：

1. 分别计算 `n_validation = max(1, floor(n * validation_ratio + 0.5))`、`n_test = max(1, floor(n * test_ratio + 0.5))`，即四舍五入（`.5` 向上），并至少各 1 条。
2. 若两者之和超过 `n - 1`，从超出自身请求配额较多的那一份开始减 1（平手先减验证集），直到训练集至少剩 1 条。
3. `n_train = n - n_validation - n_test`；`order = list(range(n))`；`random.Random(seed).shuffle(order)`。
4. `order` 前 `n_train` 个索引为训练集，接着 `n_validation` 个为验证集，最后 `n_test` 个为测试集。

这些数量只是请求比例的取整结果，极端比例或极小样本会调整以保证三份均非空。可复现性以相同 Python 版本为前提；本次输出使用 **Python 3.14.3**，可用 manifest 中的 SHA-256 核对已有 CSV。

种子/设置的记录位置：

- 内存：`DatasetSplit.seed`、`validation_ratio`、`test_ratio`、`deduplication`；组合后的 `PreparedDataset` 同样有这些字段。
- 文件：`functions/splitting/splitmanifest.json` 的 `options`，以及 `datasets.zh`、`datasets.en` 的 `seed`、`requested_validation_ratio`、`requested_test_ratio`、`deduplication` 等字段。
- 可读报告：`functions/splitting/splitreport.md` 的“划分设置/算法”。

## 3. 与归一化、统计的组合

### 内存入口：`prepare_splits()`

```python
from pipeline import prepare_splits

# raw_samples 每条是原始格式 label<TAB>text；不分词
prepared = prepare_splits(raw_samples, seed=42)

prepared.train, prepared.validation, prepared.test  # list[NormalizedSample]
for sample in prepared.train:
    print(sample.is_normal, sample.text)            # is_normal 为 bool，text 已归一化
prepared.seed
prepared.validation_ratio
prepared.test_ratio
prepared.statistics      # 去重、划分之前的归一化统计字典
prepared.deduplication   # 实际去重设置与计数
```

`prepare_splits()` 的关键字参数：`seed=42`、`validation_ratio=0.1`、`test_ratio=0.1`、`drop_empty=False`、`deduplicate=True`、`conflict_policy="drop"`。执行顺序是 `process_samples()`（内部调用 `normalize()` 并统计）→ `split_dataset()`（显式按 `sample.text` 去重、`sample.is_normal` 作标签）→ 返回。`drop_empty=True` 先在统计阶段过滤空文本再划分；默认保留空文本。保留大小写，不剥 HTML 标签。

### 文件级入口：`process_dataset_file()`

```python
from pathlib import Path
from pipeline import process_dataset_file

entry = process_dataset_file(
    Path("datasets/chinese.txt"),
    Path("output"),
    stem="chinese",
    seed=42,
    validation_ratio=0.1,
    test_ratio=0.1,
)
# 写出 output/train/chinese.csv、output/validation/chinese.csv、output/test/chinese.csv
# 返回该数据集的 manifest 条目
```

前两个位置参数为输入文件和输出根目录；`stem` 是输出文件名主干（默认无默认值，需要显式传）；其余关键字参数同 `prepare_splits()`。返回的条目含归一化统计、去重统计、最终保留数、请求/实际比例、三份子集的相对路径/哈希/计数，以及三组两两共享文本审计。输入文件只读。发生解析错误时在写文件之前抛 `SampleFormatError`，含文件名与物理行号。

### 命令行启动入口：`pipeline.py`

在总文件夹 `spamclassifier` 下运行（脚本按自身位置定位输入输出，与当前工作目录无关）：

```powershell
python -X utf8 functions\splitting\pipeline.py --seed 42 --validation-ratio 0.1 --test-ratio 0.1
```

默认读取 `datasets/chinese.txt`、`datasets/english.txt`，分别处理并共用同一随机种子；默认写出六份 CSV 及 `functions/splitting/splitmanifest.json`、`splitreport.md`。所有开关：

| 参数 | 默认 | 含义 |
|---|---|---|
| `--seed INT` | `42` | 随机种子 |
| `--validation-ratio FLOAT` | `0.1` | 请求的验证集比例 |
| `--test-ratio FLOAT` | `0.1` | 请求的测试集比例 |
| `--drop-empty` | 关闭 | 归一化后先丢弃空文本，再做统计、去重和划分 |
| `--keep-duplicates` | 不传该开关（默认去重） | 只有加上此开关才关闭去重；默认启用精确去重与冲突处理 |
| `--conflict-policy {drop,first}` | `drop` | 同文异标签时整组丢弃，或只保留首次出现样本 |
| `--zh PATH`、`--en PATH` | 包内 `datasets/*.txt` | 替换某份原始语料 |
| `--out-dir DIR` | `output` | 替换六份 CSV 的上级输出目录 |
| `--report-dir DIR` | `functions/splitting` | 替换 manifest 和报告的保存目录 |

注意 `--keep-duplicates` 是关闭去重的开关；只是想去掉冲突检测无需用它。不要手工改输出 CSV 后把它当作下一次的原始输入，直接重跑 pipeline 会覆盖生成产物。

原始记录每行 `label<TAB>text`；中文 `0`=正常、`1`=垃圾，英文 `ham`=正常、`spam`=垃圾。输出 CSV 为 `utf-8-sig`、列 `is_normal,text`，`is_normal=1` 正常、`0` 垃圾。

## 4. 实际结果（种子 42，验证 0.1，测试 0.1，默认先去重）

### 去重

| 数据集 | 去重前 | 唯一文本 | 多余重复行 | 冲突组 | 默认整组丢弃 | 最终保留 |
|---|---:|---:|---:|---:|---:|---:|
| 中文 | 10,973 | 7,764 | 3,209 | 1 | 1 | 7,763 |
| 英文 | 5,574 | 5,159 | 415 | 0 | 0 | 5,159 |
| **合计** | **16,547** | **12,923** | **3,624** | **1** | **1** | **12,922** |

中文唯一的标签冲突组是归一化后都等于“好”的 5 条原始记录（4 条正常、1 条垃圾）。去重时一组本身只保留 1 条代表；默认 `drop` 再舍弃这 1 个代表名额。合计移除 3,625 条原始归一化记录：3,624 条是多出的重复行，另外 1 个是本应保留却因整组冲突被放弃的代表（该冲突组原有 5 条，其中 4 条已计入重复行）。比旧版按行随机划分移除了重复与冲突样本，因此最终数量从 16,547 降为 12,922。

### 三份划分

| 数据集 | 子集 | 文件 | 样本数 | 占本语言比例 | 正常 | 垃圾 | 空文本 |
|---|---|---|---:|---:|---:|---:|---:|
| 中文 | 训练集 | `output/train/chinese.csv` | 6,211 | 80.0077% | 2,562 | 3,649 | 0 |
| 中文 | 验证集 | `output/validation/chinese.csv` | 776 | 9.9961% | 336 | 440 | 1 |
| 中文 | 测试集 | `output/test/chinese.csv` | 776 | 9.9961% | 326 | 450 | 0 |
| 英文 | 训练集 | `output/train/english.csv` | 4,127 | 79.9961% | 3,615 | 512 | 0 |
| 英文 | 验证集 | `output/validation/english.csv` | 516 | 10.0019% | 458 | 58 | 0 |
| 英文 | 测试集 | `output/test/english.csv` | 516 | 10.0019% | 445 | 71 | 0 |
| **合计** | **训练集** | — | **10,338** | **80.0031%** | **6,177** | **4,161** | **0** |
| **合计** | **验证集** | — | **1,292** | **9.9985%** | **794** | **498** | **1** |
| **合计** | **测试集** | — | **1,292** | **9.9985%** | **771** | **521** | **0** |

最终正常 7,742 条、垃圾 5,180 条、空文本 1 条。唯一空文本样本保留在中文验证集。去重后三个子集两两共享的归一化文本种数均为 0（审计字段 `overlap_audit`）。实际占比与请求的 0.1 略有差别，原因是整数取整。每份 CSV 的完整 SHA-256、相对路径、计数及审计见 `splitmanifest.json`。

## 5. 测试与验证

```powershell
# 在总文件夹 spamclassifier 下
$env:PYTHONDONTWRITEBYTECODE = '1'
python -X utf8 -m unittest discover -s functions\splitting -p "test*.py" -v
```

**37 项测试全部通过。** 覆盖：去重保留首次出现、冲突 `drop`/`first`、不可哈希 key、关闭去重、验证/测试比例校验与取整、极小数据与极端比例仍三份非空、少于三条报错、空输入、同种子复现、不同种子、无重漏/不修改输入或全局随机状态、生成器/任意对象保持同一对象、内存组合顺序、`drop_empty` 与去重区别、文件级内容/哈希/标签/计数、空文本与冲突样本落点、manifest 相对路径和种子、命令行开关与报告。测试临时目录位于 `functions/splitting/testtmp/`，结束后清理。

交付前独立从 `datasets/` 逐行用 `normalize()`、按归一化文本去重并用 `random.Random(42).shuffle` 重算，与六份实际 CSV、manifest 统计、文件哈希逐项核对；并验证归一化幂等、源语料副本哈希、三份子集不重叠、manifest 无绝对路径且无遗留临时文件。

## 6. 范围

当前只实现第一部分：`normalize()`、`process_samples()` / `DatasetStatistics`、`deduplicate_samples()`、`compute_split_counts()`、`split_dataset()`、`prepare_splits()`、`process_dataset_file()`、`pipeline.py`。不包含模型训练、朴素贝叶斯、分词或特征工程；模型部分由其他同学完成。所有公开接口的输入/输出/默认值/启动命令可另看 `../../functionreference.xlsx`。
