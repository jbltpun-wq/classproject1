# 垃圾邮件识别 · 第一部分（归一化、统计、去重与随机划分）

本文件夹是自包含的第一部分交付：读取原始中英文语料，统一标签和文本格式，按归一化文本去重、处理同文异标签冲突，再用可记录的随机种子划分训练集、验证集和测试集。仅使用 Python 标准库，已验证环境为 Windows、Python 3.14.3。

## 目录结构

```text
spamclassifier/
├── functions/
│   ├── normalization/
│   │   ├── normalize.py             # normalize()：单条文本归一化，不分词
│   │   ├── validateondatasets.py    # 语料归一化验收脚本
│   │   ├── validationreport.json
│   │   ├── validationreport.md
│   │   ├── testnormalize.py
│   │   └── README.md
│   ├── statistics/
│   │   ├── stats.py                 # 解析标签、逐条累计归一化统计
│   │   ├── processdatasets.py       # 生成未去重、未划分的归一化 CSV 与统计报告
│   │   ├── normalized/              # 中间文件：chinese.csv、english.csv
│   │   ├── summary.json
│   │   ├── summary.md
│   │   ├── teststatistics.py
│   │   └── README.md
│   └── splitting/
│       ├── split.py                 # 去重、计算三份数量、按种子划分
│       ├── pipeline.py              # 归一化 → 统计 → 去重 → 划分 → 写文件
│       ├── splitmanifest.json       # 种子、参数、去重计数、相对路径、统计、SHA-256
│       ├── splitreport.md
│       ├── testsplit.py
│       └── README.md
├── datasets/
│   ├── chinese.txt                  # 中文原始语料（10,973 条）
│   └── english.txt                  # 英文原始语料（5,574 条）
├── output/
│   ├── train/                       # chinese.csv、english.csv
│   ├── validation/                  # chinese.csv、english.csv
│   └── test/                        # chinese.csv、english.csv
├── functionreference.xlsx           # 函数输入/输出与启动命令速查表（给人看）
└── README.md
```

三个函数目录已改用英文用途名，统一放在 `functions/` 下；语料已复制到 `datasets/`，最终划分结果位于 `output/`。文件夹名和文件名只用英文字母（扩展名除外），不含中文、数字或下划线。

## 流程与默认行为

1. `normalize(text)`：恢复语料中的弯引号控制字符，解码 HTML 字符实体，做 Unicode NFKC、去除不可见控制字符、折叠空白；默认**保留大小写、标点、URL、电话号码、数字和 HTML 标签**，也不分词。
2. `process_samples(raw_samples)`：解析每行 `label<TAB>text`，统一标签为 `NormalizedSample(is_normal, text)`，对文本调用 `normalize()`，并统计。该一步**不去重、不划分**，空文本默认保留。
3. `split_dataset(samples, ...)`：默认先去重，再按种子洗牌并切分为训练、验证、测试三份。`deduplicate=True` 为默认；`conflict_policy="drop"` 为默认，可选 `"first"`；`deduplicate=False` 可关闭去重。输入不会原地修改。
4. `prepare_splits(raw_samples)` / `pipeline.py`：把上述步骤组合起来，输入原始样本，输出归一化、去重并划分好的内存结果或六个 CSV。

划分默认 `seed=42`、`validation_ratio=0.1`、`test_ratio=0.1`，剩下的约 80% 为训练集。比例是请求值，最终数量按整数四舍五入并保证三份非空，所以实际占比不必正好是 80%/10%/10%。训练比例不是单独参数，而是 `1 - validation_ratio - test_ratio` 后的余数。

### 去重与冲突规则

- 精确匹配单位是**归一化后的整个 `text`**，区分大小写；中文和英文分别去重，不跨语言合并；不是近重复或语义去重。
- 同一个归一化文本出现多次且标签一致，只保留最先出现的一条及其原始顺序。
- 同一个归一化文本同时出现正常和垃圾标签时：默认 `conflict_policy="drop"` 整组丢弃，不猜标签；`"first"` 只保留最先出现的那条。
- 空归一化文本也参与去重和划分。若用 `--drop-empty`，则先过滤空文本，再统计、去重、划分；统计报告仍会区分“解析总数”和“最终写出数”。
- 去重发生在划分之前，因此同一文本不会同时落入两个子集。

## 环境与运行

不需要安装第三方包。以下命令在 `spamclassifier` 根目录执行（脚本以自身位置定位包根目录，不依赖当前工作目录）：

```powershell
cd D:\zawu\dsh\task\out\spamclassifier
$env:PYTHONDONTWRITEBYTECODE = '1'

# 重新执行完整流程：读取 datasets/，写出 output/ 下三份划分及 manifest/report
python -X utf8 functions\splitting\pipeline.py --seed 42 --validation-ratio 0.1 --test-ratio 0.1

# 可选：单独做归一化验收、单独生成未去重未划分的统计中间文件
python -X utf8 functions\normalization\validateondatasets.py
python -X utf8 functions\statistics\processdatasets.py
```

默认输入只在总文件夹内：`datasets/chinese.txt`、`datasets/english.txt`。

默认输出也只在总文件夹内：

- 最终六份划分 CSV：`output/train/{chinese,english}.csv`、`output/validation/{chinese,english}.csv`、`output/test/{chinese,english}.csv`
- 划分记录：`functions/splitting/splitmanifest.json`、`functions/splitting/splitreport.md`
- 统计阶段中间文件：`functions/statistics/normalized/{chinese,english}.csv`、`functions/statistics/summary.json`、`functions/statistics/summary.md`（这是去重、划分**之前**的数据）
- 归一化验收报告：`functions/normalization/validationreport.json`、`functions/normalization/validationreport.md`
- 接口速查表：`functionreference.xlsx`

路径由 `__file__` 锚定到总文件夹，再使用包内相对路径；源代码没有硬编码 `D:\...`，也不依赖工作区外的原始样本目录。`splitmanifest.json` 中的 `source_path` 和各子集 `path` 使用相对总文件夹的 `/` 路径（例如 `datasets/chinese.txt`、`output/train/chinese.csv`），从不记录机器相关的绝对路径。

## 每份数据的格式

原始语料每行是 `label<TAB>text`（UTF-8；英文文件中的 Windows-1252 弯引号控制字符会先修复）。输出 CSV 的列为 `is_normal,text`：

- `is_normal=1`：正常短信（中文原始标签 `0` 或英文 `ham`）
- `is_normal=0`：垃圾短信（中文原始标签 `1` 或英文 `spam`）

CSV 为带 BOM 的 UTF-8、LF 换行、标准 CSV 引号转义；读取时用 `encoding="utf-8-sig"`。原始语料只读，不会被修改或删除。

## 本次结果（种子 42，验证集 10%，测试集 10%，默认先精确去重）

### 最终划分

| 数据 | 子集 | 样本数 | 占本语言保留样本 | 正常 | 垃圾 | 空文本 |
|---|---|---:|---:|---:|---:|---:|
| 中文 | 训练集 | 6,211 | 80.0077% | 2,562 | 3,649 | 0 |
| 中文 | 验证集 | 776 | 9.9961% | 336 | 440 | 1 |
| 中文 | 测试集 | 776 | 9.9961% | 326 | 450 | 0 |
| 英文 | 训练集 | 4,127 | 79.9961% | 3,615 | 512 | 0 |
| 英文 | 验证集 | 516 | 10.0019% | 458 | 58 | 0 |
| 英文 | 测试集 | 516 | 10.0019% | 445 | 71 | 0 |
| **合计** | **训练集** | **10,338** | **80.0031%** | **6,177** | **4,161** | **0** |
| **合计** | **验证集** | **1,292** | **9.9985%** | **794** | **498** | **1** |
| **合计** | **测试集** | **1,292** | **9.9985%** | **771** | **521** | **0** |

最终共保留 12,922 条（训练 10,338、验证 1,292、测试 1,292），其中正常 7,742 条、垃圾 5,180 条、空文本 1 条。每份 CSV 的文件名、相对路径、行数、标签计数、空文本数和 SHA-256 见 `splitmanifest.json`。

### 去重结果

| 数据 | 归一化后 / 去重前 | 唯一文本种数 | 多余重复行 | 同文异标签组 | 默认整组丢弃组 | 最终保留 |
|---|---:|---:|---:|---:|---:|---:|
| 中文 | 10,973 | 7,764 | 3,209 | 1 | 1 | 7,763 |
| 英文 | 5,574 | 5,159 | 415 | 0 | 0 | 5,159 |
| **合计** | **16,547** | **12,923** | **3,624** | **1** | **1** | **12,922** |

中文里唯一的冲突组是归一化后都等于“好”的一组记录（共 5 条：4 条正常、1 条垃圾）。去重时一组本身只保留 1 条代表；默认 `drop` 再舍弃这 1 个代表名额，不把它们硬分到某一份。合计移除 3,625 条原始归一化记录：3,624 条是多出的重复行，另外 1 个是本应保留却因整组冲突被放弃的代表（该冲突组原有 5 条，其中 4 条已计入重复行）。各子集两两共享的归一化文本种数均为 0。

归一化有意不剥 HTML 标签，以便把标签本身留作识别特征；这是原语料特征，不是流程错误。随机种子 `42` 同时记录在 `splitmanifest.json` 的 `options.seed`、`datasets.<语言>.seed`、内存返回值 `DatasetSplit.seed` / `PreparedDataset.seed` 以及 `splitreport.md`；manifest 的 `datasets.<语言>.deduplication` 记录去重设置和计数。相同语料、设置和 Python 版本可复现相同输出，CSV 的 SHA-256 可用于核对。

## 测试

从总文件夹执行三套 `unittest`：

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
python -X utf8 -m unittest discover -s functions\normalization -p "test*.py" -v
python -X utf8 -m unittest discover -s functions\statistics -p "test*.py" -v
python -X utf8 -m unittest discover -s functions\splitting -p "test*.py" -v
```

共 **116 项测试**：归一化 49 项、统计 30 项、去重/三份划分/端到端流程 37 项。划分测试覆盖：默认先去重、重复只保留首条、同文异标签 `drop`/`first`、关闭去重、验证集与测试集比例及取整、极小数据保证三份非空、同种子复现、不同种子改变归属、不修改输入或全局随机状态、生成器与任意对象、空集/不足三条的报错、文件级内容/哈希/统计、空文本归属、各子集无共享文本、命令行开关与相对路径。测试临时目录位于对应函数目录的 `testtmp/` 下并在结束后清理。

## 范围与后续提醒

- 本部分是数据准备：`normalize()`、统计函数 `process_samples()` / `DatasetStatistics`、去重函数 `deduplicate_samples()`、数量函数 `compute_split_counts()`、划分函数 `split_dataset()` 以及组合入口 `prepare_splits()` / `process_dataset_file()` / `pipeline.py`。不包含分词、特征提取、朴素贝叶斯训练、模型保存或预测。
- 去重后同文异标签的冲突样本默认整组丢弃；`--conflict-policy first` 是保留首次出现的替代方案。若改变该选项，需重新评估数据偏差，不能把它当作“自动修正标签”。
- 普通随机划分**未按标签分层**，因此各子集的垃圾比例可能不同（本结果中已验证见上表）。当前只按归一化文本精确去重，近重复或语义重复不在处理范围。
- 更详细的接口、字段和示例见 `functions/splitting/README.md`、`functions/statistics/README.md`、`functions/normalization/README.md`，以及独立的 `functionreference.xlsx`。
