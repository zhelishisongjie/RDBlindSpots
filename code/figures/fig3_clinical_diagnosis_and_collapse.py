"""Consolidated Figure 3: Clinical diagnostic performance, blind-spot burden, subtype errors, and clinical collapse."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
SUMMARY_DIR = REPO_ROOT / "data" / "summary_metrics"
OUT_DIR = REPO_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PREFIX = OUT_DIR / "fig3_clinical_diagnosis_and_collapse"

MODEL_ORDER = [
    ("Qwen4-max", "Qwen4-max", "#1F6F78"),
    ("KIMI-k3.1-pro", "KIMI-k3.1-pro", "#3B7A57"),
    ("DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash", "#C28538"),
    ("Llama 4 Maverick", "Llama 4 Maverick", "#A64B4B"),
]

COHORT_ORDER = [
    ("FGDD", "FGDD\n(N=642)"),
    ("SHEPHERD_MyGene2", "MyGene2\n(N=145)"),
    ("PhenopacketStore", "PhenopacketStore\n(N=2,982)"),
    ("RareBench", "RareBench\n(N=1,122)"),
]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#1A1A1A",
        "axes.titlesize": 11.2,
        "axes.labelsize": 9.6,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.0,
    }
)


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.33, linewidth=0.7, color="#888888")
        ax.set_axisbelow(True)


def main():
    xlsx_path = SUMMARY_DIR / "downstream_diagnosis_analysis.xlsx"
    overall_df = pd.read_excel(xlsx_path, sheet_name="overall_performance")
    gran_df = pd.read_excel(xlsx_path, sheet_name="granularity_and_difficulty")
    linked_df = pd.read_excel(xlsx_path, sheet_name="disease_level_linked")
    cons5_df = pd.read_excel(xlsx_path, sheet_name="gene_consensus_5level")

    fig = plt.figure(figsize=(16.6, 10.4), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.06, 1.0], width_ratios=[1.08, 1.06], hspace=0.40, wspace=0.28)

    # Panel (a): Exact MONDO Top-1 & Top-10 Accuracy across 4 cohorts
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(len(COHORT_ORDER))
    width = 0.19
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(MODEL_ORDER))

    for offset, (m_key, m_lbl, color) in zip(offsets, MODEL_ORDER):
        sub = overall_df[overall_df["model"] == m_key].set_index("cohort")
        t1 = [float(sub.loc[c, "exact_top1"]) for c, _ in COHORT_ORDER]
        t10 = [float(sub.loc[c, "exact_top10"]) for c, _ in COHORT_ORDER]
        ax_a.bar(x + offset, t10, width=width * 0.90, color=color, alpha=0.26, edgecolor=color, linewidth=0.8)
        ax_a.bar(x + offset, t1, width=width * 0.90, color=color, alpha=0.95, edgecolor="white", linewidth=0.5, label=m_lbl)
        for xi, v1, v10 in zip(x + offset, t1, t10):
            ax_a.text(xi, v10 + 1.4, f"{v10:.0f}", ha="center", va="bottom", fontsize=7.0, color="#444444")
            if v1 >= 22:
                ax_a.text(xi, v1 - 2.2, f"{v1:.0f}", ha="center", va="top", fontsize=7.0, color="white", fontweight="bold")
            else:
                ax_a.text(xi, v1 + 1.0, f"{v1:.0f}", ha="center", va="bottom", fontsize=7.0, color="#222222", fontweight="bold")

    ax_a.axvline(2.5, color="#888888", linestyle=":", linewidth=1.1)
    ax_a.text(1.0, 97.5, "Phenotype + Variant Gene", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1F4E5F")
    ax_a.text(3.0, 66.0, "Phenotype only", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#555555")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in COHORT_ORDER])
    ax_a.set_ylim(0, 118)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_ylabel("Exact MONDO Top-1 (solid) & Top-10 (shaded) (%)")
    ax_a.set_title("a   Clinical Diagnostic Accuracy Across Four Cohorts", loc="left", fontweight="bold", pad=10)
    ax_a.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.01), fontsize=7.8)
    style_ax(ax_a, "y")

    # Panel (b): 5-Level Cross-Model Consensus Staircase (Absolute Gene Recall, All 4 Cohorts Pooled)
    ax_b = fig.add_subplot(gs[0, 1])
    cons_all = cons5_df[cons5_df["scope"] == "ALL_4_COHORTS"]

    def _fmt_n5(nh: int) -> str:
        ns = sorted(cons_all.loc[cons_all["n_models_gene_hit"] == nh, "n_cases"].astype(int).unique())
        return f"N={ns[0]:,}" if len(ns) == 1 else f"N={ns[0]:,}–{ns[-1]:,}"

    groups = [
        (4, f"4/4 Hit\nShared Mastery\n({_fmt_n5(4)})"),
        (3, f"3/4 Hit\n({_fmt_n5(3)})"),
        (2, f"2/4 Hit\n({_fmt_n5(2)})"),
        (1, f"1/4 Hit\n({_fmt_n5(1)})"),
        (0, f"0/4 Hit\nShared Blind Spot\n({_fmt_n5(0)})"),
    ]
    x_b = np.arange(len(groups))
    width_b = 0.19
    offsets_b = np.linspace(-1.5 * width_b, 1.5 * width_b, len(MODEL_ORDER))
    for offset, (m_key, m_lbl, color) in zip(offsets_b, MODEL_ORDER):
        sub = cons_all[cons_all["model"] == m_key].set_index("n_models_gene_hit")
        t1 = [float(sub.loc[nh, "exact_top1"]) for nh, _ in groups]
        t10 = [float(sub.loc[nh, "exact_top10"]) for nh, _ in groups]
        ax_b.bar(x_b + offset, t10, width=width_b * 0.88, color=color, alpha=0.25, edgecolor=color, linewidth=0.75)
        ax_b.bar(x_b + offset, t1, width=width_b * 0.88, color=color, alpha=0.95, edgecolor="white", linewidth=0.45, label=m_lbl)
        for xi, v1, v10 in zip(x_b + offset, t1, t10):
            ax_b.text(xi, v10 + 1.3, f"{v10:.0f}", ha="center", va="bottom", fontsize=6.4, color="#444444")
            if v1 >= 18:
                ax_b.text(xi, v1 - 1.8, f"{v1:.0f}", ha="center", va="top", fontsize=6.4, color="white", fontweight="bold")
            else:
                ax_b.text(xi, max(v1 / 2, 2.2), f"{v1:.0f}", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")

    low_t1 = cons_all.loc[cons_all["n_models_gene_hit"] == 0, "exact_top1"]
    fail_lo = 100.0 - float(low_t1.max())
    fail_hi = 100.0 - float(low_t1.min())
    ax_b.annotate(
        f"{fail_lo:.1f}%–{fail_hi:.1f}% Top-1 Failure\nAcross All 4 Models\n(Cluster p < $10^{{-23}}$)",
        xy=(4.0, 17),
        xytext=(3.72, 74),
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color="#9E2A2B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FDF2F2", edgecolor="#C95D5D", linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#9E2A2B", lw=1.25),
    )
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([lbl for _, lbl in groups], fontsize=8.0)
    ax_b.set_ylim(0, 114)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("Exact MONDO Top-1 (solid) & Top-10 (shaded) (%)")
    ax_b.set_title("b   Clinical Accuracy by Four-Model Gene-Recall Consensus", loc="left", fontweight="bold", pad=10)
    ax_b.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.01), fontsize=7.6)
    style_ax(ax_b, "y")

    # Panel (c): Cohort Blind-Spot Burden (Absolute 4/4 Gene F1 = 0)
    ax_c = fig.add_subplot(gs[1, 0])
    rep_linked = linked_df[linked_df["model"] == "KIMI-k3.1-pro"]
    cons_groups = [
        ("4/4 Gene Hit", "Shared Mastery (4/4 Hit)", "#2A7B6F"),
        ("Mixed (1-3 Gene Hit)", "Mixed (1–3 Hit)", "#D9A441"),
        ("4/4 Gene F1 = 0", "Shared Blind Spot (4/4 Fail)", "#B64646"),
    ]
    cohort_keys = [c for c, _ in COHORT_ORDER]
    y_c = np.arange(len(cohort_keys))
    lefts = np.zeros(len(cohort_keys))

    for cg_key, cg_lbl, cg_col in cons_groups:
        pcts = []
        for ck in cohort_keys:
            sub = rep_linked[rep_linked["cohort"] == ck]
            tot = sub["n_cases"].sum()
            val = sub.loc[sub["gene_consensus_group"] == cg_key, "n_cases"].sum()
            pcts.append(100.0 * val / tot if tot > 0 else 0.0)
        pcts = np.array(pcts)
        ax_c.barh(y_c, pcts, left=lefts, height=0.56, color=cg_col, edgecolor="white", linewidth=0.7, label=cg_lbl)
        for i, (l, p) in enumerate(zip(lefts, pcts)):
            if p >= 7.0:
                ax_c.text(l + p / 2, i, f"{p:.1f}%", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")
        lefts += pcts

    for i, ck in enumerate(cohort_keys):
        sub = rep_linked[rep_linked["cohort"] == ck]
        tot = sub["n_cases"].sum()
        p_sys = 100.0 * sub.loc[sub["gene_consensus_group"] == "4/4 Gene F1 = 0", "n_cases"].sum() / tot
        if p_sys < 7.0:
            ax_c.text(101.5, i, f"Blind Spot: {p_sys:.1f}%", ha="left", va="center", fontsize=7.9, color="#B64646", fontweight="bold")

    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels(["FGDD", "MyGene2", "PhenopacketStore", "RareBench"])
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 122)
    ax_c.set_xticks([0, 20, 40, 60, 80, 100])
    ax_c.set_xlabel("Share of Linked Clinical Cases (%)")
    ax_c.set_title("c   Share of Blind-Spot Cases Across Benchmarks", loc="left", fontweight="bold", pad=10)
    ax_c.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.17), fontsize=8.0)
    style_ax(ax_c, "x")

    # Panel (d): Top-10 Prediction Granularity Breakdown (4-Model Mean)
    ax_d = fig.add_subplot(gs[1, 1])
    gran_mean = gran_df.groupby("cohort", as_index=False)[
        ["pct_exact_top10", "pct_parent_child_only_top10", "pct_sibling_only_top10", "pct_miss_top10"]
    ].mean().set_index("cohort")

    rel_specs = [
        ("pct_exact_top10", "Exact match", "#1F6F78"),
        ("pct_parent_child_only_top10", "Parent / child (1-hop)", "#68A39B"),
        ("pct_sibling_only_top10", "Sibling subtype", "#D9A441"),
        ("pct_miss_top10", "Unrelated / miss", "#C95D5D"),
    ]
    y_d = np.arange(len(cohort_keys))
    lefts_d = np.zeros(len(cohort_keys))
    for col, lbl, c_hex in rel_specs:
        vals = np.array([float(gran_mean.loc[ck, col]) for ck in cohort_keys])
        ax_d.barh(y_d, vals, left=lefts_d, height=0.56, color=c_hex, edgecolor="white", linewidth=0.7, label=lbl)
        for i, (l, v) in enumerate(zip(lefts_d, vals)):
            if v >= 8.0:
                ax_d.text(l + v / 2, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")
        lefts_d += vals

    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels(["FGDD", "MyGene2", "PhenopacketStore", "RareBench"])
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 102)
    ax_d.set_xlabel("Share of Top-10 Predictions (4-Model Mean, %)")
    ax_d.set_title("d   Diagnostic Specificity of Top-10 Predictions", loc="left", fontweight="bold", pad=10)
    ax_d.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8.0)
    style_ax(ax_d, "x")

    for ext, kw in [(".png", {"dpi": 300}), (".pdf", {}), (".tif", {"dpi": 300})]:
        fig.savefig(OUT_PREFIX.with_suffix(ext), bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print(f"Saved Fig. 3 -> {OUT_PREFIX}.png")


if __name__ == "__main__":
    main()
