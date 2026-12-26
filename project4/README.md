# 当代人工智能 · 实验四：Seq2Seq 序列生成模型的设计与实现

- **学生姓名**：郭宇航
- **学生学号**：10234507018
- **任务基准**：`bentrevett/multi30k` 德译英（`DE → EN`）序列生成，严格保留官方 `train (29,000) / validation (1,014) / test (1,000)` 划分

---

## 1. 环境与依赖

- **验证平台**：macOS（Apple M3, 16 GB 统一内存, Metal `mps` 后端）；代码同时支持 Linux / Windows `cuda` 与 `cpu` 自动回退。
- **Python 与核心库版本**：Python `3.12.6`、PyTorch `2.9.1`、`transformers 5.15.0`、`tokenizers 0.22.2`、`datasets 5.2.0`、`bert-score 0.3.13`、`nltk 3.10.4`、`sacrebleu 2.6.0`、`rouge-score 0.1.2`、`matplotlib 3.10.0`。
- **安装命令**：
  ```bash
  pip install -r requirements.txt
  ```

---

## 2. 数据与目录结构

- **数据来源**：[`bentrevett/multi30k`](https://huggingface.co/datasets/bentrevett/multi30k)，每条样本包含 `de`（德语源句）与 `en`（英语目标句）两个字段。
- **防泄漏与提交隔离设计**：下载的数据集、训练好的分词器以及模型检查点统一存放在运行期自动创建的 `.cache_local/` 目录中，**绝不混入提交压缩包**。
- **目录结构**：
  ```text
  .
  ├── code/
  │   ├── download_assets.py        # 下载官方 Multi30k 并校验 DeBERTa BERTScore 连通性
  │   ├── run_all.py                # 主实验、五大消融与机制诊断实验一键复现入口
  │   ├── plot_figures.py           # 生成实验报告全部矢量 PDF 图表
  │   ├── seq2seq/
  │   │   ├── data.py               # 数据加载（严守原划分）、Train-only BPE/Word 分词与动态批处理
  │   │   ├── decoding.py           # 贪心解码（含/不含 KV-Cache）与长度归一化束搜索
  │   │   ├── diagnostics.py        # 源位置梯度敏感度、100句注意力遮挡因果检验、句长分桶分析
  │   │   ├── metrics.py            # BLEU-1/2/4, ROUGE-L, BERTScore (deberta-large-mnli) 统一评测
  │   │   ├── train.py              # 统一确定性训练、验证集早停选模与吞吐计时
  │   │   └── models/
  │   │       ├── factory.py        # 等参数量（~3.80M，误差 ≤0.21%）模型配置注册表与参数审计
  │   │       ├── rnn_seq2seq.py    # 手写 GRU/LSTM Seq2Seq（无注意力瓶颈 & Bahdanau 加性注意力）
  │   │       └── transformer.py    # 全手写 Transformer（Post/Pre-LN, RMSNorm, RoPE, SwiGLU, KV-Cache）
  │   └── tests/
  │       └── test_seq2seq.py       # 单元测试（划分完整性、等参数量 <1%、因果掩码防泄漏、KV-Cache 一致性）
  ├── report.pdf                    # 实验报告（严格基于课程模板编译，≤8 页）
  ├── README.md                     # 本运行与复现说明
  └── requirements.txt              # 依赖清单
  ```

---

## 3. 运行顺序

在项目根目录（即 `code/` 所在目录）按顺序执行以下命令即可完整复现：

```bash
# 第一步：下载 Multi30k 官方数据并核验 microsoft/deberta-large-mnli BERTScore 环境
python code/download_assets.py

# 第二步：运行全部单元测试（校验参数量误差 <1%、因果掩码零泄漏、KV-Cache 等价性）
python -m unittest discover -s code/tests -v

# 第三步：一键运行主线三随机种子对照 + 消融实验 + 机制诊断（支持断点续跑）
python code/run_all.py --stage all

# （可选分阶段运行）
python code/run_all.py --stage main         # 主线等参数模型 x 3 随机种子 (42, 2026, 3407)
python code/run_all.py --stage ablations    # 分词消融、架构演进变体、双侧超参扫描与解码测速
python code/run_all.py --stage diagnostics  # 位置梯度敏感度、100句注意力遮挡检验与句长分桶分析

# 第四步：根据 results/ 下的实验 JSON 生成报告全部矢量 PDF 图表
python code/plot_figures.py
```

---

## 4. 实验配置

- **数据划分与分词**：严格固定 `29,000 / 1,014 / 1,000` 划分不变；默认采用**仅在训练集拟合**的联合子词 `Joint BPE-4000`（Metaspace 无损还原），另设 `Word-4000` 与 `Word-8000` 词级词表作为表示层消融对照。
- **随机种子协议**：核心架构均在 `seed ∈ {42, 2026, 3407}` 三个配对随机种子下独立训练与评估，汇报 `均值 ± 样本标准差`。
- **严格等参数量对齐（~3.80M 总参数，共享 772,000 词嵌入/输出头参数）**：
  - `M1: Vanilla-GRU`（2 层 BiGRU 编码器 + 2 层 GRU 解码器，`hidden=261`，总参数 `3,803,707`）
  - `M1b: Vanilla-LSTM`（2 层 BiLSTM 编码器 + 2 层 LSTM 解码器，`hidden=218`，总参数 `3,798,904`）
  - `M2: Attn-GRU`（2 层 BiGRU + Bahdanau 加性注意力，`hidden=232`，总参数 `3,800,656`）
  - `M3/T0: Scratch-Transformer (Post-LN)`（全手写 3+3 层，`d_model=192, heads=6, d_ff=732`，总参数 `3,803,848`）
  - `T1: Pre-LN + RMSNorm`（总参数 `3,801,352`）
  - `T1.5: Pre-LN + RMSNorm + RoPE`（总参数 `3,801,352`）
  - `T2: Pre-LN + RMSNorm + RoPE + SwiGLU`（`d_ff` 按 `2/3` 缩放为 `488`，总参数 `3,795,808`）
- **优化与选模协议**：`AdamW`（线性预热 + 余弦退火、梯度裁剪 `1.0`、标签平滑 `0.1`），**仅依据验证集 `BLEU-4` 选取最佳轮次权重**，最后在 1,000 条测试集上一次性统一评测。

---

## 5. 结果与提交

- **评测输出位置**：所有模型训练曲线、最佳轮次与测试集五项指标（`BLEU-1`、`BLEU-2`、`BLEU-4`、`ROUGE-L`、`BERTScore`）自动保存至 `results/*.json`（其中三随机种子汇总表位于 `results/main_3seed_summary.json`）。
- **防虚高评测准则**：所有子词或词级模型输出先完整还原（detokenize）为自然英文句子，再统一送入 `code/seq2seq/metrics.py` 计算语料级 `BLEU-1/2/4`、`ROUGE-L` 以及基于 `microsoft/deberta-large-mnli`（`lang="en"`，默认参数）的 `BERTScore Average F1`。
- **图表位置**：`report_src/figures/fig1_*.pdf` 至 `fig5_*.pdf`。
- **提交包格式**：`10234507018_郭宇航_Seq2Seq.zip`（仅含 `code/`、`report.pdf`、`README.md`、`requirements.txt`，不含任何数据集或模型权重）。

---

## 6. 复现核验与已知限制

- **快速核验方法与预期输出**：
  1. 运行 `python code/download_assets.py`，终端应输出指导书第 6 页同款两句英文测试的 `BERTScore Average F1: 0.879202`（与指导书截图 `0.87920266` 一致）；
  2. 运行 `python -m unittest discover -s code/tests -v`，7 项结构、等参数量（`<1%`）、掩码防泄漏与 KV-Cache 等价性测试应全部显示 `OK`；
  3. 完整运行 `python code/run_all.py --stage all` 后，`results/main_3seed_summary.json` 预期测试集三随机种子（`42 / 2026 / 3407`）贪心解码均值如下：
     - `M1: Vanilla-GRU (3.80M)`：`BLEU-4 = 11.93 ± 1.44`，`ROUGE-L = 40.73 ± 2.27`，`BERTScore = 70.41 ± 0.34`
     - `M2: Attn-GRU (3.80M)`：`BLEU-4 = 34.10 ± 0.39`，`ROUGE-L = 65.99 ± 0.31`，`BERTScore = 80.54 ± 0.44`
     - `M3/T0: Post-LN Scratch-Transformer (3.80M)`：`BLEU-4 = 35.36 ± 0.36`，`ROUGE-L = 67.20 ± 0.54`，`BERTScore = 82.29 ± 0.31`
     - `T2: Modern Scratch-Transformer (3.80M)`：`BLEU-4 = 38.08 ± 0.25`，`ROUGE-L = 69.36 ± 0.19`，`BERTScore = 83.71 ± 0.06`（主种子开启长度归一化束搜索 `Beam-4` 后达 `BLEU-4 = 38.81 / 39.87`、`BERTScore = 85.14`）。
- **兼容性修复说明**：在 `transformers >= 5.x` 环境下，`DebertaTokenizer` 默认 `model_max_length` 为哨兵值 `10^30`，直接调用 `bert-score 0.3.13` 会在 Rust 分词截断层触发 `OverflowError: int too big to convert`。`code/seq2seq/metrics.py` 已自动将其安全限制为 DeBERTa 真实最大位置长度 `512`，完全不影响默认评分数值。
- **已知限制**：
  1. Multi30k 主要由简洁的图像描述短句组成（训练集德语平均约 12.4 词），因此长距离依赖退化主要体现在 `≥19` 词的分桶子集上，尚不能完全代表篇章级机器翻译场景；
  2. 本实验在 ~3.80M 轻量参数和单语对从头训练（无大规模双语预训练）条件下开展，遇到训练集罕见的视觉专有名词或多实体复杂修饰从句时，仍会出现细粒度属性错配（报告第 6 节对此类失败样本做了专门追踪分析）。
