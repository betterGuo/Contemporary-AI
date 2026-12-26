"""Generate all publication-grade vector PDF figures for the Lab 4 LaTeX report.

Strictly follows Lab 1 Review Slide 7 ("Use figures to observe trends/distributions;
use tables to verify exact numbers; never duplicate identical data across both"):
  - fig1_convergence_efficiency.pdf
  - fig2_hyperparam_interior_optima.pdf
  - fig3_decoding_kvcache_pareto.pdf
  - fig4_gradient_and_length_buckets.pdf
  - fig5_attention_heatmap_and_masking.pdf
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_lab4_cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    if len(here.parents) >= 3 and (here.parents[2] / "results").exists():
        return here.parents[2]
    return here.parents[1]


ROOT_DIR = _resolve_project_root()
RESULTS_DIR = ROOT_DIR / "results"
FIG_DIR = ROOT_DIR / "report_src" / "figures"

# Colorblind-safe academic palette
PALETTE = {
    "m1": "#7F8C8D",       # Slate gray: M1 Vanilla-GRU
    "m1b": "#A569BD",      # Muted purple: M1b Vanilla-LSTM
    "m2": "#E67E22",       # Warm orange: M2 Attn-GRU
    "m3": "#2980B9",       # Royal blue: M3 Post-LN Transformer
    "t1": "#16A085",       # Teal: T1 Pre-RMSNorm
    "t2": "#C0392B",       # Crimson red: T2 Modern Transformer
    "t2b": "#8E1B10",      # Deep crimson: T2 + Beam Search
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.sans-serif": [
                "Arial Unicode MS",
                "Hiragino Sans GB",
                "Songti SC",
                "Heiti TC",
                "STHeiti",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "font.size": 9.0,
            "axes.titlesize": 9.8,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _load(name: str) -> dict:
    with (RESULTS_DIR / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_fig1_convergence_efficiency() -> None:
    seeds = [42, 2026, 3407]
    specs = [
        ("m1_vanilla_gru", "M1: Vanilla-GRU", PALETTE["m1"], "--"),
        ("m2_attn_gru", "M2: Attn-GRU", PALETTE["m2"], "-."),
        ("m3_transformer_postln", "M3: Post-LN Transformer", PALETTE["m3"], "-"),
        ("t2_transformer_modern", "T2: Pre-RMSNorm+RoPE+SwiGLU", PALETTE["t2"], "-"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.45))

    for preset, label, color, ls in specs:
        runs = [_load(f"main_{preset}_s{s}.json") for s in seeds]
        epochs = [h["epoch"] for h in runs[0]["train_summary"]["history"]]
        bleu_mat = np.array([[h["val_bleu4"] for h in r["train_summary"]["history"]] for r in runs])
        time_mat = np.array(
            [np.cumsum([h["epoch_time_sec"] for h in r["train_summary"]["history"]]) for r in runs]
        )

        b_mean = bleu_mat.mean(axis=0)
        b_std = bleu_mat.std(axis=0, ddof=1)
        t_mean = time_mat.mean(axis=0)

        ax1.plot(epochs, b_mean, label=label, color=color, linestyle=ls, linewidth=1.8)
        ax1.fill_between(epochs, b_mean - b_std, b_mean + b_std, color=color, alpha=0.13)

        ax2.plot(
            t_mean,
            b_mean,
            label=label,
            color=color,
            linestyle=ls,
            linewidth=1.8,
            marker="o",
            markersize=2.6,
            markevery=3,
        )

    ax1.set_title("(a) 验证集 BLEU-4 随训练轮次收敛曲线（3 种子均值±标准差）", fontweight="bold")
    ax1.set_xlabel("训练轮次 (Epoch)")
    ax1.set_ylabel("Validation BLEU-4 (%)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9)

    ax2.set_title("(b) 等参数量 (~3.80M) 下真实墙钟训练耗时 vs 验证集 BLEU-4", fontweight="bold")
    ax2.set_xlabel("累计训练墙钟时间 (秒, Apple M3 MPS)")
    ax2.set_ylabel("Validation BLEU-4 (%)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_convergence_efficiency.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_hyperparam_interior_optima() -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.0, 3.25))

    # (a) Learning rate sweep on T2 (two-sided interior peak)
    lr_items = [
        (5e-4, "5e-4", _load("sweep_lr_5e-4_t2_s42.json")),
        (1.0e-3, "1e-3", _load("sweep_lr_1.0e-3_t2_s42.json")),
        (2.0e-3, "2e-3", _load("main_t2_transformer_modern_s42.json")),
        (4.0e-3, "4e-3", _load("sweep_lr_4.0e-3_t2_s42.json")),
        (8.0e-3, "8e-3", _load("sweep_lr_8.0e-3_t2_s42.json")),
    ]
    x_lr = np.arange(len(lr_items))
    val_lr = [r["train_summary"]["best_val_bleu4"] for _, _, r in lr_items]
    test_lr = [r["test_greedy"]["metrics"]["bleu4"] for _, _, r in lr_items]
    ax1.plot(x_lr, val_lr, "o-", color=PALETTE["t2"], linewidth=1.9, label="Valid BLEU-4")
    ax1.plot(x_lr, test_lr, "s--", color=PALETTE["m3"], linewidth=1.6, label="Test BLEU-4")
    for xi, yi, ti in zip(x_lr, val_lr, test_lr):
        ax1.annotate(f"{yi:.2f}", (xi, max(yi, ti)), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7.6)
    ax1.set_xticks(x_lr)
    ax1.set_xticklabels([tag for _, tag, _ in lr_items])
    ax1.set_title("(a) 峰值学习率双侧扫描 (T2)", fontweight="bold")
    ax1.set_xlabel("峰值学习率 (Peak LR)")
    ax1.set_ylabel("BLEU-4 (%)")
    ax1.margins(y=0.18)
    ax1.legend(loc="lower center", frameon=True)

    # (b) Label smoothing sweep
    ls_items = [
        ("0.00", _load("sweep_ls_0.00_t2_s42.json")),
        ("0.05", _load("sweep_ls_0.05_t2_s42.json")),
        ("0.10", _load("main_t2_transformer_modern_s42.json")),
        ("0.20", _load("sweep_ls_0.20_t2_s42.json")),
    ]
    x_ls = np.arange(len(ls_items))
    val_ls = [r["train_summary"]["best_val_bleu4"] for _, r in ls_items]
    test_ls = [r["test_greedy"]["metrics"]["bleu4"] for _, r in ls_items]
    ax2.plot(x_ls, val_ls, "o-", color=PALETTE["t2"], linewidth=1.9, label="Valid BLEU-4")
    ax2.plot(x_ls, test_ls, "s--", color=PALETTE["m3"], linewidth=1.6, label="Test BLEU-4")
    for xi, yi, ti in zip(x_ls, val_ls, test_ls):
        ax2.annotate(f"{yi:.2f}", (xi, max(yi, ti)), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7.6)
    ax2.set_xticks(x_ls)
    ax2.set_xticklabels([tag for tag, _ in ls_items])
    ax2.set_title("(b) 标签平滑 ε 双侧扫描 (T2)", fontweight="bold")
    ax2.set_xlabel("Label Smoothing ε")
    ax2.set_ylabel("BLEU-4 (%)")
    ax2.margins(y=0.18)
    ax2.legend(loc="lower center", frameon=True)

    # (c) RNN Teacher Forcing / Scheduled Sampling sweep on M2
    tf_items = [
        ("0.30", _load("sweep_tf_0.30_m2_s42.json")),
        ("0.60", _load("sweep_tf_0.60_m2_s42.json")),
        ("0.85", _load("main_m2_attn_gru_s42.json")),
        ("1.00", _load("sweep_tf_1.00_m2_s42.json")),
        ("1.0→0.5\n(衰减)", _load("sweep_tf_sched10to05_m2_s42.json")),
    ]
    x_tf = np.arange(len(tf_items))
    val_tf = [r["train_summary"]["best_val_bleu4"] for _, r in tf_items]
    test_tf = [r["test_greedy"]["metrics"]["bleu4"] for _, r in tf_items]
    ax3.plot(x_tf, val_tf, "o-", color=PALETTE["m2"], linewidth=1.9, label="Valid BLEU-4")
    ax3.plot(x_tf, test_tf, "s--", color=PALETTE["m1"], linewidth=1.6, label="Test BLEU-4")
    for xi, yi, ti in zip(x_tf, val_tf, test_tf):
        ax3.annotate(f"{yi:.2f}", (xi, max(yi, ti)), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7.6)
    ax3.set_xticks(x_tf)
    ax3.set_xticklabels([tag for tag, _ in tf_items])
    ax3.set_title("(c) Teacher Forcing 暴露偏差扫描 (M2)", fontweight="bold")
    ax3.set_xlabel("Teacher Forcing 比例 / 策略")
    ax3.set_ylabel("BLEU-4 (%)")
    ax3.margins(y=0.18)
    ax3.legend(loc="lower center", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_hyperparam_interior_optima.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_decoding_kvcache_pareto() -> None:
    dec = _load("ablation_decoding_and_kvcache.json")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.0, 3.3))

    # (a) Beam Size k sweep
    beams = dec["beam_size_sweep"]
    ks = [b["beam_size"] for b in beams]
    b_val = [b["val_bleu4"] for b in beams]
    b_test = [b["test_metrics"]["bleu4"] for b in beams]
    ax1.plot(ks, b_val, "o-", color=PALETTE["t2"], linewidth=1.9, label="Valid BLEU-4")
    ax1.plot(ks, b_test, "s--", color=PALETTE["m3"], linewidth=1.7, label="Test BLEU-4")
    for k, v in zip(ks, b_test):
        ax1.annotate(f"{v:.2f}", (k, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.8)
    ax1.set_title("(a) 束搜索宽度 k 扫描 (α=0.6)", fontweight="bold")
    ax1.set_xlabel("Beam Width k")
    ax1.set_ylabel("BLEU-4 (%)")
    ax1.set_xticks(ks)
    ax1.margins(y=0.18)
    ax1.legend(loc="lower right", frameon=True)

    # (b) Length Penalty alpha sweep at k=4
    alphas = dec["length_penalty_sweep"]
    a_vals = [a["length_penalty"] for a in alphas]
    a_bleu = [a["val_bleu4"] for a in alphas]
    a_len = [a["avg_hyp_words"] for a in alphas]
    ax2_twin = ax2.twinx()
    ax2_twin.spines["top"].set_visible(False)
    l1 = ax2.plot(a_vals, a_bleu, "o-", color=PALETTE["t2"], linewidth=1.9, label="Valid BLEU-4")
    l2 = ax2_twin.plot(a_vals, a_len, "^:", color=PALETTE["m2"], linewidth=1.7, label="平均译文词数")
    ax2.set_title("(b) 长度惩罚 α 对质量与句长影响 (k=4)", fontweight="bold")
    ax2.set_xlabel("长度归一化系数 α")
    ax2.set_ylabel("Valid BLEU-4 (%)", color=PALETTE["t2"])
    ax2_twin.set_ylabel("平均生成英文词数", color=PALETTE["m2"])
    ax2_twin.grid(False)
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="lower right", frameon=True)

    # (c) Batch=1 vs Batch=64 Autoregressive Latency Bar Chart (KV-Cache speedup!)
    lat = dec["latency_benchmark"]
    keys = [
        ("m1_vanilla_gru", "M1\nGRU"),
        ("m2_attn_gru", "M2\nAttn-GRU"),
        ("t2_transformer_no_kvcache", "T2\n无Cache"),
        ("t2_transformer_with_kvcache", "T2\nKV-Cache"),
    ]
    x = np.arange(len(keys))
    w = 0.36
    b1_ms = [lat[k]["batch1_ms_per_sent"] for k, _ in keys]
    b64_ms = [lat[k]["batch64_ms_per_sent"] for k, _ in keys]

    bars1 = ax3.bar(x - w / 2, b1_ms, width=w, color=PALETTE["m3"], alpha=0.88, label="单句流式 (Batch=1)")
    bars2 = ax3.bar(x + w / 2, b64_ms, width=w, color=PALETTE["t2"], alpha=0.88, label="批处理 (Batch=64)")
    for b in bars1:
        h = b.get_height()
        ax3.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.2)
    for b in bars2:
        h = b.get_height()
        ax3.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.2)
    ax3.set_xticks(x)
    ax3.set_xticklabels([lbl for _, lbl in keys])
    ax3.set_title("(c) 自回归贪心解码单句延迟对比", fontweight="bold")
    ax3.set_ylabel("平均单句耗时 (ms / sentence)")
    ax3.margins(y=0.20)
    ax3.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_decoding_kvcache_pareto.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_gradient_and_length_buckets() -> None:
    grads = _load("diag_position_gradients.json")
    buckets = _load("diag_length_buckets.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.5))

    # (a) Source-Position Gradient Sensitivity
    g_specs = [
        ("m1_vanilla_gru", "M1: Vanilla-GRU", PALETTE["m1"], "o--"),
        ("m1b_vanilla_lstm", "M1b: Vanilla-LSTM", PALETTE["m1b"], "s:"),
        ("m2_attn_gru", "M2: Attn-GRU", PALETTE["m2"], "^-."),
        ("m3_transformer_postln", "M3: Post-LN Transformer", PALETTE["m3"], "d-"),
        ("t2_transformer_modern", "T2: Pre-RMSNorm+RoPE+SwiGLU", PALETTE["t2"], "*-"),
    ]
    for preset, label, color, style in g_specs:
        g = grads[preset]
        ax1.plot(
            g["bin_centers"],
            g["normalized_grad_mean"],
            style,
            color=color,
            linewidth=1.8,
            markersize=4.5,
            label=f"{label} (首/尾={g['start_to_end_ratio']:.2f})",
        )
    ax1.axhline(1.0, color="#555555", linestyle=":", linewidth=1.0, alpha=0.6)
    ax1.set_title("(a) 编码器各相对位置的损失梯度敏感度分布", fontweight="bold")
    ax1.set_xlabel("归一化源句词位置 (0.05=句首 → 0.95=句尾)")
    ax1.set_ylabel(r"句内归一化梯度范数 $\|\partial \mathcal{L} / \partial e_i\|_2$")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.5)

    # (b) Length Buckets BLEU-4 Degradation
    b_order = ["short_le10", "med_11_14", "long_15_18", "vlong_ge19"]
    x_labels = [f"{buckets[k]['label']}\n(n={buckets[k]['count']})" for k in b_order]
    xb = np.arange(len(b_order))

    b_specs = [
        ("m1_vanilla_gru", "M1: Vanilla-GRU", PALETTE["m1"], "o--"),
        ("m1b_vanilla_lstm", "M1b: Vanilla-LSTM", PALETTE["m1b"], "s:"),
        ("m2_attn_gru", "M2: Attn-GRU", PALETTE["m2"], "^-."),
        ("m3_transformer_postln", "M3: Post-LN Transformer", PALETTE["m3"], "d-"),
        ("t2_transformer_modern_beam4", "T2 + Beam-4", PALETTE["t2b"], "*-"),
    ]
    for m_key, label, color, style in b_specs:
        if m_key not in buckets[b_order[0]]["models"]:
            continue
        vals = [buckets[bk]["models"][m_key]["bleu4"] for bk in b_order]
        ax2.plot(xb, vals, style, color=color, linewidth=1.85, markersize=4.8, label=label)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(x_labels)
    ax2.set_title("(b) 测试集按源德语句长分桶的 BLEU-4 退化曲线", fontweight="bold")
    ax2.set_xlabel("源句词数区间 (样本数 n)")
    ax2.set_ylabel("Test BLEU-4 (%)")
    ax2.legend(loc="lower left", frameon=True, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_gradient_and_length_buckets.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_attention_heatmap_and_masking() -> None:
    cases = _load("diag_attention_and_cases.json")
    mask_audit = _load("diag_attention_masking_100.json")

    attn_m2 = cases["attention_heatmap_example"]["m2_attn_gru"]
    attn_t2 = cases["attention_heatmap_example"]["t2_transformer_modern"]

    fig = plt.figure(figsize=(11.4, 3.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.12, 1.0], wspace=0.42)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Helper for clean attention heatmap (trim <bos>/<eos> for visual clarity if >2 tokens)
    def _draw_heatmap(ax, item: dict, title: str, show_ylabel: bool = True) -> None:
        mat = np.array(item["attn_mean"], dtype=np.float32)
        src_toks = item["src_pieces"]
        trg_toks = item["trg_pieces"]
        # Strip <bos> at col 0 and <eos> at last col/row if length permits
        if len(src_toks) > 3 and len(trg_toks) > 2:
            mat = mat[:-1, 1:-1]
            src_toks = src_toks[1:-1]
            trg_toks = trg_toks[:-1]
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.0)
        ax.set_xticks(range(len(src_toks)))
        ax.set_xticklabels(src_toks, rotation=45, ha="right", fontsize=7.0)
        ax.set_yticks(range(len(trg_toks)))
        ax.set_yticklabels(trg_toks, fontsize=7.0)
        ax.set_title(title, fontweight="bold", fontsize=9.2)
        ax.set_xlabel("德语源句词元 (Source)")
        if show_ylabel:
            ax.set_ylabel("英文译文词元 (Target)")
        ax.grid(False)
        plt.colorbar(im, ax=ax, fraction=0.044, pad=0.025)

    _draw_heatmap(ax1, attn_m2, "(a) M2: Attn-GRU 注意力对齐", show_ylabel=True)
    _draw_heatmap(ax2, attn_t2, "(b) T2: Transformer 交叉注意力均值", show_ylabel=False)

    # (c) 100-Sentence Quantitative Masking Audit Bar Chart
    conds = [("high_attn", "高响应源词\n遮挡"), ("random", "随机源词\n遮挡"), ("low_attn", "低响应源词\n遮挡")]
    x = np.arange(len(conds))
    w = 0.26
    for offset, (preset, lbl, col) in zip(
        [-w, 0.0, w],
        [
            ("m2_attn_gru", "M2: Attn-GRU", PALETTE["m2"]),
            ("m3_transformer_postln", "M3: Post-LN", PALETTE["m3"]),
            ("t2_transformer_modern", "T2: Modern", PALETTE["t2"]),
        ],
    ):
        vals = [mask_audit[preset]["conditions"][ck]["prob_drop_pct_mean"] for ck, _ in conds]
        bars = ax3.bar(x + offset, vals, width=w, color=col, alpha=0.88, label=lbl)
        for b in bars:
            h = b.get_height()
            ax3.annotate(
                f"{h:.1f}",
                (b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=7.0,
            )

    ax3.set_xticks(x)
    ax3.set_xticklabels([lbl for _, lbl in conds])
    ax3.set_title("(c) 100句注意力单源词遮挡因果检验", fontweight="bold", fontsize=9.2)
    ax3.set_ylabel("原预测目标词概率平均下降 (百分点)")
    ax3.margins(y=0.18)
    ax3.legend(loc="upper right", frameon=True, fontsize=7.5)

    fig.savefig(FIG_DIR / "fig5_attention_heatmap_and_masking.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()
    plot_fig1_convergence_efficiency()
    plot_fig2_hyperparam_interior_optima()
    plot_fig3_decoding_kvcache_pareto()
    plot_fig4_gradient_and_length_buckets()
    plot_fig5_attention_heatmap_and_masking()
    print(f"[Figures] Successfully generated 5 vector PDF figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
