"""Generate all publication-grade vector PDF figures for Lab 5 Multimodal Sentiment Report.

Outputs to `report_src/figures/`:
  - fig1_convergence_and_cm.pdf
  - fig2_hyperparam_interior_optima.pdf
  - fig3_disambiguation_and_gate_counterfactual.pdf
  - fig4_patch_heatmaps_and_occlusion.pdf
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
from PIL import Image

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_lab5_cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _resolve_lab5_root() -> Path:
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "results").exists() and (p / "project5").exists():
            return p
    return here.parents[2]


LAB5_ROOT = _resolve_lab5_root()
RESULTS_DIR = LAB5_ROOT / "results"
PROJECT5_DIR = LAB5_ROOT / "project5"
FIG_DIR = LAB5_ROOT / "report_src" / "figures"

PAL = {
    "img": "#7F8C8D",
    "txt": "#2980B9",
    "late": "#16A085",
    "concat": "#8E44AD",
    "gmu": "#E67E22",
    "cmgf": "#C0392B",
    "bug": "#34495E",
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
            "font.size": 8.8,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "grid.linestyle": "--",
        }
    )


def _load(fname: str) -> dict:
    return json.loads((RESULTS_DIR / fname).read_text(encoding="utf-8"))


def plot_fig1_convergence_and_cm() -> None:
    fig = plt.figure(figsize=(11.2, 3.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.32)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    seeds = [42, 2026, 3407]
    specs = [
        ("image_only", "Image-Only", PAL["img"], ":"),
        ("text_only", "Text-Only", PAL["txt"], "--"),
        ("early_concat", "Early-Concat", PAL["concat"], "-."),
        ("gmu", "GMU (门控单元)", PAL["gmu"], "-."),
        ("cmgf", "CMGF-Net (本文)", PAL["cmgf"], "-"),
    ]
    for ft, lbl, col, ls in specs:
        runs = [_load(f"main_{ft}_s{s}.json") for s in seeds]
        eps = [h["epoch"] for h in runs[0]["history"]]
        mat = np.array([[h["val_macro_f1"] for h in r["history"]] for r in runs])
        mean_v = mat.mean(axis=0)
        std_v = mat.std(axis=0, ddof=1)
        ax1.plot(eps, mean_v, ls, color=col, linewidth=1.85, marker="o", markersize=3.5, label=lbl)
        ax1.fill_between(eps, mean_v - std_v, mean_v + std_v, color=col, alpha=0.12)

    if (RESULTS_DIR / "bug_repro_full_unfreeze_single_lr_s42.json").exists():
        bug = _load("bug_repro_full_unfreeze_single_lr_s42.json")
        b_eps = [h["epoch"] for h in bug["history"]]
        b_f1 = [h["val_macro_f1"] for h in bug["history"]]
        ax1.plot(b_eps, b_f1, "x:", color=PAL["bug"], linewidth=1.4, label="全解冻单高LR (Bug#2)")

    ax1.set_title("(a) 验证集 Macro-F1 收敛曲线 (3种子均值±标准差)", fontweight="bold")
    ax1.set_xlabel("训练轮次 (Epoch)")
    ax1.set_ylabel("Validation Macro-F1 (%)")
    ax1.set_xticks(eps)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), frameon=True, fontsize=7.1)

    # Confusion matrices: Standard CE / Text-Only vs CMGF-Net + Logit Adjustment
    base_cm = np.array(_load("ablation_loss_ce_cmgf_s42.json")["best_val_metrics"]["confusion_matrix"], dtype=float)
    ours_cm = np.array(_load("main_cmgf_s42.json")["best_val_metrics"]["confusion_matrix"], dtype=float)
    cls_names = ["Neg", "Neu", "Pos"]

    for ax, cm_raw, title in (
        (ax2, base_cm, "(b) 普通交叉熵 (CE) 混淆矩阵"),
        (ax3, ours_cm, "(c) CMGF + Logit-Adj 混淆矩阵"),
    ):
        row_sums = cm_raw.sum(axis=1, keepdims=True).clip(min=1.0)
        cm_pct = 100.0 * cm_raw / row_sums
        im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=92)
        ax.grid(False)
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(cls_names)
        ax.set_yticklabels(cls_names)
        ax.set_xlabel("预测类别 (Predicted)")
        ax.set_ylabel("真实类别 (True)")
        ax.set_title(title, fontweight="bold")
        for r in range(3):
            for c in range(3):
                val = cm_pct[r, c]
                cnt = int(cm_raw[r, c])
                txt_col = "white" if val > 52 else "#1B2631"
                ax.text(c, r, f"{val:.1f}%\n({cnt})", ha="center", va="center", color=txt_col, fontsize=7.5)

    fig.savefig(FIG_DIR / "fig1_convergence_and_cm.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_hyperparam_interior_optima() -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.1, 3.2))

    # (a) Late Fusion weight lambda in [0, 1]
    main_sum = _load("main_fusion_and_backbone_summary.json")
    lsweep = main_sum["late_fusion_lambda_sweep_s42"]
    lams = [x["lambda_text"] for x in lsweep]
    l_f1 = [x["macro_f1"] for x in lsweep]
    l_acc = [x["accuracy"] for x in lsweep]
    ax1.plot(lams, l_f1, "o-", color=PAL["late"], linewidth=1.9, label="Macro-F1")
    ax1.plot(lams, l_acc, "s--", color=PAL["txt"], linewidth=1.6, label="Accuracy")
    best_i = int(np.argmax(l_f1))
    ax1.annotate(
        f"峰值 λ={lams[best_i]:.2f}\n({l_f1[best_i]:.2f}%)",
        (lams[best_i], l_f1[best_i]),
        xytext=(0, -24),
        textcoords="offset points",
        ha="center",
        fontsize=7.4,
        fontweight="bold",
        color=PAL["late"],
    )
    ax1.set_title("(a) 决策融合文本权重 λ 双侧扫描", fontweight="bold")
    ax1.set_xlabel("文本分支权重 λ (0=纯图, 1=纯文)")
    ax1.set_ylabel("验证集指标 (%)")
    ax1.legend(loc="lower right", frameon=True)

    # (b) Modality Dropout p_mdrop sweep
    md_items = [
        ("0.00", _load("sweep_mdrop_0.00_cmgf_s42.json")),
        ("0.15", _load("main_cmgf_s42.json")),
        ("0.30", _load("sweep_mdrop_0.30_cmgf_s42.json")),
        ("0.50", _load("sweep_mdrop_0.50_cmgf_s42.json")),
    ]
    x_md = np.arange(len(md_items))
    full_f1 = [r["best_val_metrics"]["macro_f1"] for _, r in md_items]
    miss_txt_f1 = [r["missing_modality_ablation"]["input_text_only"]["macro_f1"] for _, r in md_items]
    ax2.plot(x_md, full_f1, "o-", color=PAL["cmgf"], linewidth=1.9, label="多模态完整输入 Macro-F1")
    ax2.plot(x_md, miss_txt_f1, "^--", color=PAL["gmu"], linewidth=1.6, label="仅输入文本(缺图) Macro-F1")
    for xi, yi in zip(x_md, full_f1):
        ax2.annotate(f"{yi:.2f}", (xi, yi), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7.5, color=PAL["cmgf"])
    ax2.set_xticks(x_md)
    ax2.set_xticklabels([t for t, _ in md_items])
    ax2.set_title("(b) Modality Dropout 概率扫描", fontweight="bold")
    ax2.set_xlabel("训练期模态随机丢弃率 p_mdrop")
    ax2.set_ylabel("Validation Macro-F1 (%)")
    ax2.set_ylim(51.0, 72.0)
    ax2.legend(loc="lower left", frameon=True, fontsize=7.2)

    # (c) Backbone Learning Rate sweep
    lr_items = [
        ("1e-6", _load("sweep_lrbb_1e-6_cmgf_s42.json")),
        ("5e-6", _load("sweep_lrbb_5e-6_cmgf_s42.json")),
        ("2e-5", _load("main_cmgf_s42.json")),
        ("6e-5", _load("sweep_lrbb_6e-5_cmgf_s42.json")),
        ("2e-4", _load("sweep_lrbb_2e-4_cmgf_s42.json")),
    ]
    x_lr = np.arange(len(lr_items))
    lr_f1 = [r["best_val_metrics"]["macro_f1"] for _, r in lr_items]
    lr_acc = [r["best_val_metrics"]["accuracy"] for _, r in lr_items]
    ax3.plot(x_lr, lr_f1, "o-", color=PAL["cmgf"], linewidth=1.9, label="Macro-F1")
    ax3.plot(x_lr, lr_acc, "s--", color=PAL["txt"], linewidth=1.6, label="Accuracy")
    for xi, yi in zip(x_lr, lr_f1):
        ax3.annotate(f"{yi:.2f}", (xi, yi), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7.4, color=PAL["cmgf"], fontweight="bold" if yi == max(lr_f1) else "normal")
    for xi, ai in zip(x_lr, lr_acc):
        ax3.annotate(f"{ai:.2f}", (xi, ai), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7.2, color=PAL["txt"])
    ax3.set_xticks(x_lr)
    ax3.set_xticklabels([t for t, _ in lr_items])
    ax3.set_title("(c) 预训练骨干微调学习率扫描", fontweight="bold")
    ax3.set_xlabel("骨干峰值学习率 (lr_backbone)")
    ax3.set_ylabel("验证集指标 (%)")
    ax3.set_ylim(63.5, 80.5)
    ax3.legend(loc="lower left", frameon=True, fontsize=7.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_hyperparam_interior_optima.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_disambiguation_and_gate_counterfactual() -> None:
    cv_sum = _load("cv5_ensemble_and_conflict_audit.json")
    gate_cf = _load("diag_gate_counterfactuals.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.4))

    # (a) Stratified subsets across all 4,000 OOF predictions
    strata = [
        (
            "全量数据\n(n=4000)",
            cv_sum["text_only_5fold_oof_full_4000"]["accuracy"],
            cv_sum["cmgf_5fold_oof_full_4000"]["accuracy"],
        ),
        (
            f"弱文本子集\n(n={cv_sum['weak_text_subset_oof_4000']['num_samples']})",
            cv_sum["weak_text_subset_oof_4000"]["text_only"]["accuracy"],
            cv_sum["weak_text_subset_oof_4000"]["cmgf"]["accuracy"],
        ),
        (
            f"文本高熵歧义\n(n={cv_sum['high_text_entropy_ambiguous_subset_oof']['num_samples']})",
            cv_sum["high_text_entropy_ambiguous_subset_oof"]["text_only"]["accuracy"],
            cv_sum["high_text_entropy_ambiguous_subset_oof"]["cmgf"]["accuracy"],
        ),
        (
            f"真同文异图\n(n={cv_sum['true_diff_image_conflict_subset_oof']['num_samples']}, 9组)",
            cv_sum["true_diff_image_conflict_subset_oof"]["text_only"]["accuracy"],
            cv_sum["true_diff_image_conflict_subset_oof"]["cmgf"]["accuracy"],
        ),
    ]
    x = np.arange(len(strata))
    w = 0.34
    t_vals = [s[1] for s in strata]
    c_vals = [s[2] for s in strata]

    b1 = ax1.bar(x - w / 2, t_vals, width=w, color=PAL["txt"], alpha=0.88, label="Text-Only (5折 OOF)")
    b2 = ax1.bar(x + w / 2, c_vals, width=w, color=PAL["cmgf"], alpha=0.90, label="CMGF-Net (5折 OOF)")
    for b in b1:
        h = b.get_height()
        ax1.annotate(f"{h:.1f}%", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.6)
    for b, tv in zip(b2, t_vals):
        h = b.get_height()
        diff = h - tv
        ax1.annotate(
            f"{h:.1f}%\n(+{diff:.1f})",
            (b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=7.4,
            fontweight="bold",
            color=PAL["cmgf"],
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in strata])
    ax1.set_ylabel("5折交叉验证盲测准确率 (%)")
    ax1.set_title("(a) 评价条件分层对比：视觉在同文异签样本上的消歧效应", fontweight="bold")
    ax1.margins(y=0.22)
    ax1.legend(loc="lower left", frameon=True)

    # (b) Gate Counterfactual Stress Test: Clean vs Blur vs Shuffled Mismatch
    r_keys = [
        ("clean_paired", "正常配对原图"),
        ("gaussian_blur", "重度高斯模糊"),
        ("shuffled_mismatch", "跨样本随机错配图"),
    ]
    xr = np.arange(len(r_keys))
    cmgf_f1 = [gate_cf[k]["cmgf"]["macro_f1"] for k, _ in r_keys]
    concat_f1 = [gate_cf[k]["early_concat"]["macro_f1"] for k, _ in r_keys]
    v_gates = [100.0 * gate_cf[k]["visual_gate_mean"] for k, _ in r_keys]

    ax2_t = ax2.twinx()
    ax2_t.spines["top"].set_visible(False)
    ax2_t.grid(False)

    l1 = ax2.plot(xr, cmgf_f1, "o-", color=PAL["cmgf"], linewidth=2.0, label="CMGF-Net Macro-F1")
    l2 = ax2.plot(xr, concat_f1, "s--", color=PAL["concat"], linewidth=1.7, label="Early-Concat Macro-F1")
    l3 = ax2_t.bar(xr, v_gates, width=0.32, color=PAL["gmu"], alpha=0.28, label="CMGF 视觉门控权重均值 (%)")

    for xi, gv in zip(xr, v_gates):
        ax2_t.annotate(f"g_v={gv:.1f}%", (xi, gv), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.4, color="#A04000")

    ax2.set_xticks(xr)
    ax2.set_xticklabels([lbl for _, lbl in r_keys])
    ax2.set_ylabel("Validation Macro-F1 (%)")
    ax2_t.set_ylabel("视觉门控平均权重 g_vis (%)", color="#A04000")
    ax2.set_title("(b) 视觉退化/错配反事实实验与门控自适应抑制", fontweight="bold")
    ax2.margins(y=0.18)
    ax2_t.set_ylim(0, max(65.0, max(v_gates) * 1.35))

    handles1, labels1 = ax2.get_legend_handles_labels()
    handles2, labels2 = ax2_t.get_legend_handles_labels()
    ax2.legend(handles1 + handles2, labels1 + labels2, loc="lower left", frameon=True, fontsize=7.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_disambiguation_and_gate_counterfactual.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_patch_heatmaps_and_occlusion() -> None:
    hm_data = _load("diag_heatmaps_and_badcases.json")
    occ = _load("diag_patch_occlusion_100.json")
    cases = hm_data["vision_rescued_cases_with_7x7_attn"]

    fig = plt.figure(figsize=(11.2, 3.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.18], wspace=0.34)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    for ax, idx_pos, tag_letter in ((ax1, 2, "a"), (ax2, 8, "b")):
        c = cases[idx_pos]
        img_path = PROJECT5_DIR / "data" / f"{c['guid']}.jpg"
        with Image.open(img_path) as im:
            rgb = im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
        attn_7x7 = np.array(c["patch_attn_7x7"], dtype=np.float32)
        attn_norm = (attn_7x7 - attn_7x7.min()) / max(1e-6, float(attn_7x7.max() - attn_7x7.min()))
        attn_img = Image.fromarray(np.uint8(255 * attn_norm)).resize((224, 224), Image.Resampling.BICUBIC)

        ax.imshow(rgb)
        ax.imshow(np.asarray(attn_img) / 255.0, cmap="jet", alpha=0.44, vmin=0.0, vmax=1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(
            f"({tag_letter}) 样本 #{c['guid']} (真值:{c['true_label']})\n"
            f"纯文本误判:{c['text_only_pred']} → CMGF修正:{c['cmgf_pred']}",
            fontsize=8.3,
            fontweight="bold",
        )
        short_txt = c["cleaned_text"][:31] + ("..." if len(c["cleaned_text"]) > 31 else "")
        ax.set_xlabel(f"文本: {short_txt}", fontsize=7.3)

    # (c) 100-Image 25% Spatial Patch Occlusion Bar Chart
    conds = [("high_attn", "高响应块遮挡\n(Top 25%)"), ("random", "随机块遮挡\n(Random 25%)"), ("low_attn", "低响应块遮挡\n(Low 25%)")]
    xc = np.arange(len(conds))
    w = 0.34
    v_drops = [occ["visual_stream_prob_drop_pct"][k]["mean"] for k, _ in conds]
    m_drops = [occ["multimodal_prob_drop_pct"][k]["mean"] for k, _ in conds]

    bars_v = ax3.bar(xc - w / 2, v_drops, width=w, color=PAL["gmu"], alpha=0.88, label="视觉分支预测概率下降")
    bars_m = ax3.bar(xc + w / 2, m_drops, width=w, color=PAL["cmgf"], alpha=0.90, label="多模态融合预测概率下降")
    for b in list(bars_v) + list(bars_m):
        h = b.get_height()
        ax3.annotate(
            f"{h:.2f}",
            (b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=7.4,
        )
    ax3.set_xticks(xc)
    ax3.set_xticklabels([lbl for _, lbl in conds])
    ax3.set_ylabel("原预测类别概率平均下降 (百分点)")
    ax3.set_title("(c) 100张验证图等面积 (24.5%) 块遮挡因果检验", fontweight="bold")
    ax3.margins(y=0.20)
    ax3.legend(loc="upper right", frameon=True)

    fig.savefig(FIG_DIR / "fig4_patch_heatmaps_and_occlusion.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()
    plot_fig1_convergence_and_cm()
    plot_fig2_hyperparam_interior_optima()
    plot_fig3_disambiguation_and_gate_counterfactual()
    plot_fig4_patch_heatmaps_and_occlusion()
    print(f"[Lab 5 Figures] Generated 4 vector PDF figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
