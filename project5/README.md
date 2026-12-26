# Project 5: Multimodal Sentiment Analysis via Cross-Modal Gated Fusion (`CMGF-Net`)

[![Python 3.12](https://img.shields.io/badge/Python-3.12.6-blue.svg)](https://www.python.org/)
[![PyTorch 2.9](https://img.shields.io/badge/PyTorch-2.9.1-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/Course-Contemporary%20AI%20Lab%205-green.svg)](https://github.com/betterGuo/Contemporary-AI/tree/project5/project5)

- **课程名称**：当代人工智能（实验五：多模态情感分析）
- **学生姓名**：郭宇航（学号：`10234507018`）
- **GitHub 仓库地址**：`https://github.com/betterGuo/Contemporary-AI/tree/project5/project5`

本仓库实现了面向社交媒体配对图文三分类情感分析（`positive` / `neutral` / `negative`）的 **跨模态词元-图像块注意力与不确定度可靠性门控融合网络（`CMGF-Net`）**，并提供了严格控制变量的双轴架构对照（单模态、Late Fusion、Early Concat、GMU、`CMGF-Net` × 三类视觉-语言预训练骨干）、从数据与 Bad Case 出发的三轮迭代消融、100 图等面积块遮挡与图文错配反事实检验，以及用于盲测集预测的 5 折分层交叉验证概率校准集成流水线。

---

## 1. 环境与依赖 (Environment & Dependencies)

- **测试硬件与系统**：macOS（Apple M3, 16 GB 统一内存, Metal `mps` 加速后端）；代码自动兼容 Linux / Windows `cuda` 与 `cpu`。
- **核心软件版本**：
  - `Python == 3.12.6`
  - `torch == 2.9.1`, `torchvision == 0.24.1`
  - `transformers == 5.15.0`
  - `scikit-learn == 1.7.2`, `Pillow == 11.1.0`, `numpy == 2.2.3`, `scipy == 1.15.2`, `matplotlib == 3.10.0`
- **一键安装依赖**：
  ```bash
  pip install -r requirements.txt
  ```

---

## 2. 代码文件结构与数据放置 (Repository Structure & Data Layout)

遵循课程提交规范，**原始数据集（`data/*.jpg`、`data/*.txt`）与模型权重检查点（`*.pt`）均已通过 `.gitignore` 严格隔离，不上传至仓库**。本地复现时，请将官方解压后的 `project5/` 数据目录置于仓库同级父目录下（或参考下方目录树）：

```text
project5/                             # 本分支仓库根目录
├── README.md                         # 项目架构、环境、完整复现流程及参考仓库/论文说明
├── requirements.txt                  # Python 依赖清单
├── report.pdf                        # 实验五最终报告（严格沿用课程官方模板，≤8 页，首页附 GitHub 链接）
├── test_without_label.txt            # 最终测试集 511 条情感预测文件（共 512 行，已通过格式契约校验）
└── code/
    ├── download_backbones.py         # 预下载并核验 Twitter-RoBERTa、RoBERTa、CLIP ViT-B/32 与 ResNet-50
    ├── run_all.py                    # 全流程总控脚本（支持分阶段运行与断点续跑）
    ├── plot_figures.py               # 生成报告全部高精度矢量 PDF 图表
    ├── multimodal/
    │   ├── __init__.py
    │   ├── data.py                   # UTF-8 -> GB18030 无损解码、四级推文清洗、情感保护增强与分层划分
    │   ├── train_eval.py             # 差分学习率训练循环、Logit-Adjustment 长尾损失、缺模态评测与契约导出
    │   ├── diagnostics.py            # 100图等面积块遮挡因果检验、模糊/错配门控反事实实验与样本追踪
    │   └── models/
    │       ├── __init__.py
    │       ├── backbones.py          # 三组视觉-语言骨干封装与顶层选择性解冻控制
    │       └── fusion.py             # Text-Only, Image-Only, Late Fusion, Early Concat, GMU 及 CMGF-Net
    └── tests/
        ├── __init__.py
        └── test_multimodal.py        # 单元测试（编码零乱码、清洗规则、注意力归一化、512行结果文件校验）
```

---

## 3. 完整执行与复现流程 (Step-by-Step Execution Pipeline)

在仓库根目录下依次执行以下命令即可从头复现全部实验结果、图表与测试集预测文件：

```bash
# Step 1: 下载并核验预训练视觉与文本骨干模型连通性
python code/download_backbones.py

# Step 2: 运行单元测试套件（核验 GB18030 无损解码、跨模态注意力形状与提交文件 512 行格式契约）
python -m unittest discover -s code/tests -v

# Step 3: 一键运行全部主实验、三轮迭代消融、5折集成盲测生成与因果反事实诊断
python code/run_all.py --stage all --epochs 5 --device auto

# （也可按需分阶段独立执行）
python code/run_all.py --stage main         # 6种单/多模态融合 x 3随机种子 (42/2026/3407) + 3类骨干对齐对照
python code/run_all.py --stage ablations    # 文本清洗四步消融、图像增强对照、长尾损失消融、Bug#2复现与双侧超参扫描
python code/run_all.py --stage cv_and_diag  # 5折分层交叉验证集成导出 test_without_label.txt + 100图遮挡与门控反事实检验

# Step 4: 根据实测落盘的 results/*.json 生成报告全部矢量 PDF 插图
python code/plot_figures.py
```

---

## 4. 实验配置与核心设计摘要 (Experimental Protocol)

- **数据划分与防泄漏协议**：从 `train.txt`（4,000 条：`positive 59.70%`、`negative 29.83%`、`neutral 10.48%`）按固定种子 `42` 进行 `80% / 20%` 分层抽样（`3,200 训练 / 800 验证`），严禁读取 `data/` 中未被索引的 358 对冗余文件；核心对比均在 `{42, 2026, 3407}` 三个随机种子下独立训练并汇报 `Accuracy` 与 `Macro-F1` 的 `均值 ± 样本标准差`。
- **关键工程修复**：针对 1,061 个（占全集 `23.5%`）非 UTF-8 推文文件，实现 `UTF-8 → GB18030` 严格级联解码，完整保留西文省略号与日文/汉字标签；采用**顶层选择性解冻 + 差分学习率（骨干 `2e-5` / 融合头 `3e-4`）**避免预训练空间漂移；采用 **Logit-Adjusted 损失**（$\tau=0.55$）缓解 `10.48%` `neutral` 少数类坍缩。
- **最终测试集生成**：在验证集锁定最优架构与超参数后，在全部 4,000 条标注样本上运行 **5 折分层交叉验证（5-Fold Stratified CV）**，对 5 个折叠模型的校准预测概率取均值生成 `test_without_label.txt`（511 条测试预测：`positive` 285 条 [55.77%]、`negative` 166 条 [32.49%]、`neutral` 60 条 [11.74%]）。

### 核心验证集定量对比摘要 (3 配对随机种子 `{42, 2026, 3407}` 均值 ± 标准差)

| 模型 / 融合机制 | 可训练参数 | Val Accuracy (%) | Val Macro-F1 (%) | Neutral F1 (%) | 仅输文本 F1 (%) | 仅输图像 F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Text-Only` (Twitter-RoBERTa) | 22.28M | 69.92 ± 0.63 | 59.49 ± 0.72 | 34.27 ± 3.05 | 59.49 (本态) | — |
| `Image-Only` (CLIP ViT-B/32) | 14.61M | 73.63 ± 0.25 | 63.29 ± 1.07 | 38.97 ± 3.42 | — | 63.29 (本态) |
| `Late Fusion` (决策级加权融合) | 36.82M | **78.25 ± 1.48** | 68.48 ± 0.96 | 43.89 ± 2.61 | 54.43 ± 1.33 | 63.07 ± 0.86 |
| `Early Concat` (特征拼接 MLP) | 36.95M | 77.79 ± 0.83 | 67.80 ± 0.87 | 43.72 ± 2.57 | 52.64 ± 4.14 | 61.61 ± 0.89 |
| `GMU` (门控多模态单元) | 37.09M | 77.33 ± 0.62 | 66.73 ± 0.31 | 40.31 ± 1.90 | 51.82 ± 1.83 | 60.28 ± 1.70 |
| **`CMGF-Net` (本文残差门控)** | 37.39M | 77.08 ± 1.13 | **68.50 ± 0.29** | **45.59 ± 0.55** | **56.86 ± 1.43** | **63.21 ± 1.72** |
| **`CMGF-Net` (5 折全量 OOF, n=4000)** | 37.39M | 76.83 | **68.24** | **48.54** | — | — |

---

## 5. 参考仓库与学术文献 (Referenced Repositories & Papers)

本项目的工程组织、预训练模型接口与融合算法设计参考了以下开源仓库与学术论文：

### 参考开源仓库 (Repositories)
1. **HuggingFace Transformers** (`https://github.com/huggingface/transformers`)：用于加载 `AutoModel`、`AutoTokenizer` 与 `CLIPModel` 预训练权重。
2. **CardiffNLP TweetEval / TimeLMs** (`https://github.com/cardiffnlp/tweeteval`)：参考其社交媒体推文 `@user` / `http` 规范化约定及 `cardiffnlp/twitter-roberta-base-sentiment-latest` 权重。
3. **OpenAI CLIP** (`https://github.com/openai/CLIP`)：参考 `ViT-B/32` 视觉图像块特征提取与图像均值/方差标准化参数。
4. **PyTorch Torchvision** (`https://github.com/pytorch/vision`)：用于 `ResNet-50 (IMAGENET1K_V2)` 对照基线及图像几何/高斯模糊变换。
5. **GloGNN README Template** (`https://github.com/RecklessRonan/GloGNN/blob/master/readme.md`)：遵循课程指导书推荐的学术代码仓库文档结构规范。

### 参考文献 (Papers)
1. Radford A, Kim J W, Hallacy C, et al. *Learning Transferable Visual Models From Natural Language Supervision (CLIP)*. ICML, 2021.
2. Barbieri F, Camacho-Collados J, Neves L, Espinosa-Anke L. *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification*. Findings of EMNLP, 2020.
3. Loureiro D, Barbieri F, Neves L, et al. *TimeLMs: Diachronic Language Models from Twitter*. ACL System Demonstrations, 2022.
4. Arevalo J, Solorio T, Montes-y-Gómez M, González F A. *Gated Multimodal Units for Information Fusion (GMU)*. ICLR Workshop, 2017.
5. Tsai Y H H, Bai S, Liang P P, et al. *Multimodal Transformer for Unaligned Multimodal Language Sequences (MulT)*. ACL, 2019.
6. Menon A K, Jayasumana S, Rawat A S, et al. *Long-Tail Learning via Logit Adjustment*. ICLR, 2021.
7. Niu T, Zhu S, Pang L, El Saddik A. *Sentiment Analysis on Multi-View Social Data (MVSA)*. MMM, 2016.
