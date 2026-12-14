"""Consolidated Figure 5 (2x3, 6-panel NC layout): Gene-anchored pre-inference patient risk stratification,
database guardrail comparison, and real multi-gene LLM inference stress testing.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
SUMMARY_DIR = REPO_ROOT / "data" / "summary_metrics"
OUT_DIR = REPO_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PREFIX = OUT_DIR / "fig5_patient_risk_stratification"

MODEL_ORDER = [
    ("Qwen4-max", "#1F6F78"),
    ("KIMI-k3.1-pro", "#3B7A57"),
    ("DeepSeek-V4.1-Flash", "#C28538"),
    ("Llama 4 Maverick", "#A64B4B"),
]

AGG_SPECS = [
    ("mean_across_genes", "Mean across genes", "#1F6F78", "o", "-"),
    ("max_across_genes", "Max across genes", "#3B7A57", "s", "-"),
    ("median_across_genes", "Median across genes", "#C28538", "^", "--"),
    ("min_across_genes", "Min across genes", "#A64B4B", "D", ":"),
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
        "axes.titlesize": 10.6,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "legend.fontsize": 7.2,
    }
)


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.33, linewidth=0.7, color="#888888")
        ax.set_axisbelow(True)


def main():
    xl_path = SUMMARY_DIR / "inference_time_triage_analysis.xlsx"
    sig_df = pd.read_excel(xl_path, sheet_name="signal_auroc_comparison")
    tier_df = pd.read_excel(xl_path, sheet_name="three_risk_tiers")
    test_df = pd.read_excel(xl_path, sheet_name="tier_statistical_tests")
    wf_df = pd.read_excel(xl_path, sheet_name="two_stage_workflow_summary")
    curve_df = pd.read_excel(xl_path, sheet_name="risk_coverage_curve")
    mg_path = SUMMARY_DIR / "multigene_real_inference_analysis.xlsx"
    mg_acc = pd.read_excel(mg_path, sheet_name="accuracy_and_hijacking")
    mg_hj = pd.read_excel(mg_path, sheet_name="hijacking_by_true_tier")
    mg_auroc = pd.read_excel(mg_path, sheet_name="real_multigene_auroc")

    fig = plt.figure(figsize=(20.6, 11.0), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.08, 1.0], width_ratios=[1.08, 1.02, 1.02], hspace=0.40, wspace=0.30)

    # ------------------------------------------------------------------
    # Panel (a): Gene-anchored failure detection & two-stage verification
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    ps_sig = sig_df[sig_df["scope"] == "PhenopacketStore"]

    sig_specs = [
        ("Pre-diagnosis gene perplexity (min)", "Gene perplexity\n(lowest across recalled)", False, True),
        ("Pre-diagnosis phenotype perplexity (min)", "Phenotype perplexity\n(lowest)", False, False),
        ("Pre-diagnosis overall perplexity (min)", "Overall perplexity\n(lowest)", False, False),
        ("Pre-diagnosis gene blind spot only", "Gene blind spot only\n(without perplexity)", False, False),
        ("Post-diagnosis HPO/OMIM consistency check", "HPO/OMIM gene\nconsistency guardrail", False, False),
        ("Two-stage (pre-diagnosis gene ppl + HPO/OMIM)", "Combined\n(Gene ppl + HPO/OMIM)", False, True),
        ("True disease gene perplexity (upper bound)", "Disease-anchored\ngene perplexity", True, False),
    ]

    y_pos = np.array([6.95, 5.95, 4.95, 3.95, 2.33, 1.33, -0.30])
    bh = 0.175
    offsets = np.linspace(1.5 * bh, -1.5 * bh, len(MODEL_ORDER))

    for off, (m_lbl, color) in zip(offsets, MODEL_ORDER):
        sub = ps_sig[ps_sig["model"] == m_lbl].set_index("signal")
        for yi, (s_key, _, is_ref, is_bold) in zip(y_pos, sig_specs):
            val = float(sub.loc[s_key, "top10_fail_auroc"])
            ax_a.barh(
                yi + off,
                val,
                height=bh * 0.88,
                color=color,
                alpha=0.45 if is_ref else 0.92,
                edgecolor=color if is_ref else "white",
                linewidth=0.8 if is_ref else 0.4,
                hatch="///" if is_ref else None,
                label=m_lbl if (s_key == sig_specs[0][0]) else None,
            )
            ax_a.text(
                val + 0.007,
                yi + off,
                f"{val:.2f}",
                va="center",
                ha="left",
                fontsize=6.3,
                color="#444444" if is_ref else "#1A1A1A",
                fontweight="bold" if is_bold else "normal",
            )

    ax_a.text(0.458, 7.62, "Model-internal pre-inference signals (zero database)", ha="left", va="center", fontsize=7.4, fontweight="bold", color="#1F4E5F")
    ax_a.axhline(3.28, color="#888888", linestyle="--", linewidth=0.9, alpha=0.85)
    ax_a.text(0.458, 3.00, "Post-inference database guardrail & combined", ha="left", va="center", fontsize=7.4, fontweight="bold", color="#444444")
    ax_a.axhline(0.66, color="#888888", linestyle="--", linewidth=0.9, alpha=0.85)
    ax_a.text(0.458, 0.38, "Disease-anchored comparator (true disease known)", ha="left", va="center", fontsize=7.3, fontweight="bold", color="#666666")

    ax_a.axvline(0.50, color="#999999", linestyle=":", linewidth=0.9)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([lbl for _, lbl, _, _ in sig_specs], fontsize=7.4)
    for tick_lbl, (_, _, _, is_bold) in zip(ax_a.get_yticklabels(), sig_specs):
        if is_bold:
            tick_lbl.set_fontweight("bold")
    ax_a.set_xlim(0.45, 0.96)
    ax_a.set_ylim(-0.95, 9.05)
    ax_a.set_xlabel("Top-10 Failure AUROC (PhenopacketStore, N = 2,982)")
    ax_a.set_title("a   Pre-Inference Perplexity vs Database Guardrail", loc="left", fontweight="bold", pad=10)
    ax_a.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.01), fontsize=6.9)
    style_ax(ax_a, "x")

    # ------------------------------------------------------------------
    # Panel (b): Gene-anchored three-tier risk stratification
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    ps_tier = tier_df[tier_df["scope"] == "PhenopacketStore"]
    ps_test = test_df[test_df["scope"] == "PhenopacketStore"]

    tiers = [
        ("Low risk", "Tier 1 (Low)\nKnown gene,\nlow gene ppl"),
        ("Moderate risk", "Tier 2 (Moderate)\nKnown gene,\nhigh gene ppl"),
        ("High risk", "Tier 3 (High)\nGene blind spot\n(never recalled)"),
    ]
    x_b = np.arange(len(tiers))
    bw = 0.19
    x_offs = np.linspace(-1.5 * bw, 1.5 * bw, len(MODEL_ORDER))

    for off, (m_lbl, color) in zip(x_offs, MODEL_ORDER):
        sub = ps_tier[ps_tier["model"] == m_lbl].set_index("risk_tier")
        t1 = [float(sub.loc[t, "exact_top1"]) for t, _ in tiers]
        t10 = [float(sub.loc[t, "exact_top10"]) for t, _ in tiers]
        ax_b.bar(x_b + off, t10, width=bw * 0.90, color=color, alpha=0.25, edgecolor=color, linewidth=0.8)
        ax_b.bar(x_b + off, t1, width=bw * 0.90, color=color, alpha=0.95, edgecolor="white", linewidth=0.5, label=m_lbl)
        for xi, v1, v10 in zip(x_b + off, t1, t10):
            ax_b.text(xi, v10 + 1.4, f"{v10:.0f}", ha="center", va="bottom", fontsize=6.7, color="#444444")
            if v1 >= 15:
                ax_b.text(xi, v1 - 2.0, f"{v1:.0f}", ha="center", va="top", fontsize=6.6, color="white", fontweight="bold")
            else:
                ax_b.text(xi, v1 / 2.0, f"{v1:.0f}", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")

    hi_fail10 = ps_tier[ps_tier["risk_tier"] == "High risk"]["top10_fail_rate"]
    hi_viol = 100.0 - ps_tier[ps_tier["risk_tier"] == "High risk"]["omim_match_rate"]
    ax_b.annotate(
        f"{hi_fail10.min():.0f}%–{hi_fail10.max():.0f}% Top-10 Failure\n({hi_viol.min():.0f}%–{hi_viol.max():.0f}% violate input gene)",
        xy=(2.0, 18.0),
        xytext=(1.95, 56.0),
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color="#9E2A2B",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FDF2F2", edgecolor="#C95D5D", linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#9E2A2B", lw=1.2),
    )

    d10_lo = float(ps_test["delta_low_vs_mod_top10_pp"].min())
    d10_hi = float(ps_test["delta_low_vs_mod_top10_pp"].max())
    ax_b.text(
        0.52,
        92.0,
        f"Tier 1 vs Tier 2: +{d10_lo:.0f} to +{d10_hi:.0f} Top-10 pp\n(all p < $10^{{-20}}$)",
        ha="center",
        va="center",
        fontsize=7.2,
        color="#1F4E5F",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F2F7F8", edgecolor="#B5CDD1", linewidth=0.8),
    )

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([lbl for _, lbl in tiers], fontsize=7.6)
    ax_b.set_ylim(0, 114)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("Exact MONDO Top-1 (solid) & Top-10 (shaded) (%)")
    ax_b.set_title("b   Gene-Anchored Three-Tier Risk Stratification", loc="left", fontweight="bold", pad=10)
    ax_b.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.01), fontsize=6.9)
    style_ax(ax_b, "y")

    # ------------------------------------------------------------------
    # Panel (c): Selective accuracy-coverage curve
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    ps_curve = curve_df[curve_df["scope"] == "PhenopacketStore"]
    ps_wf = wf_df[wf_df["scope"] == "PhenopacketStore"]

    for m_lbl, color in MODEL_ORDER:
        sub_c = ps_curve[
            (ps_curve["model"] == m_lbl) & (ps_curve["method"] == "Pre-diagnosis gene perplexity (min)")
        ].sort_values("coverage_pct")
        ax_c.plot(
            sub_c["coverage_pct"],
            sub_c["selective_top10"],
            marker="o",
            markersize=3.8,
            linewidth=2.0,
            color=color,
            label=m_lbl,
        )
        r_t1 = ps_wf[(ps_wf["model"] == m_lbl) & (ps_wf["policy"] == "Stage 1: Retain Tier 1 only")].iloc[0]
        r_t12 = ps_wf[(ps_wf["model"] == m_lbl) & (ps_wf["policy"] == "Stage 1: Defer Tier 3 (retain Tier 1 + 2)")].iloc[0]
        r_2s = ps_wf[(ps_wf["model"] == m_lbl) & (ps_wf["policy"] == "Two-stage: Stage 1 (Tier 1) + Stage 2 (HPO/OMIM)")].iloc[0]
        ax_c.scatter([r_t1["pct_retained"]], [r_t1["retained_exact_top10"]], marker="*", s=125, color=color, edgecolor="white", linewidth=0.7, zorder=6)
        ax_c.scatter([r_t12["pct_retained"]], [r_t12["retained_exact_top10"]], marker="D", s=36, facecolor="white", edgecolor=color, linewidth=1.4, zorder=5)
        ax_c.scatter([r_2s["pct_retained"]], [r_2s["retained_exact_top10"]], marker="^", s=52, color=color, edgecolor="#111111", linewidth=0.7, zorder=6)

    ov_mean = (
        ps_curve[ps_curve["method"] == "Pre-diagnosis overall perplexity (min)"]
        .groupby("coverage_pct", as_index=False)["selective_top10"]
        .mean()
        .sort_values("coverage_pct")
    )
    ax_c.plot(
        ov_mean["coverage_pct"],
        ov_mean["selective_top10"],
        linestyle="--",
        linewidth=1.5,
        color="#666666",
        label="Overall ppl (4-model mean)",
    )
    ax_c.scatter([], [], marker="*", s=85, color="#333333", label="Tier 1 only (pre-inference)")
    ax_c.scatter([], [], marker="D", s=30, facecolor="white", edgecolor="#333333", linewidth=1.2, label="Tier 1 + Tier 2")
    ax_c.scatter([], [], marker="^", s=42, color="#333333", edgecolor="#111111", linewidth=0.6, label="Tier 1 + HPO/OMIM guardrail")

    t1_sel = ps_wf[ps_wf["policy"] == "Stage 1: Retain Tier 1 only"]
    base_sel = ps_wf[ps_wf["policy"] == "No triage (all cases)"]
    two_sel = ps_wf[ps_wf["policy"] == "Two-stage: Stage 1 (Tier 1) + Stage 2 (HPO/OMIM)"]
    note_c = (
        f"Tier 1 only ({t1_sel['pct_retained'].min():.0f}%–{t1_sel['pct_retained'].max():.0f}% retained):\n"
        f"Top-10: {base_sel['retained_exact_top10'].min():.0f}%–{base_sel['retained_exact_top10'].max():.0f}% → "
        f"{t1_sel['retained_exact_top10'].min():.0f}%–{t1_sel['retained_exact_top10'].max():.0f}%\n"
        f"With HPO/OMIM: {two_sel['retained_exact_top10'].min():.0f}%–{two_sel['retained_exact_top10'].max():.0f}% Top-10"
    )
    ax_c.text(
        0.03,
        0.05,
        note_c,
        transform=ax_c.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.0,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F6F8F9", edgecolor="#CCCCCC", linewidth=0.8),
    )

    ax_c.set_xlim(7, 103)
    ax_c.set_ylim(0, 108)
    ax_c.set_xticks([10, 20, 40, 60, 80, 100])
    ax_c.set_xlabel("Cases Retained (%)")
    ax_c.set_ylabel("Exact MONDO Top-10 Accuracy (%)")
    ax_c.set_title("c   Selective Accuracy–Coverage Curve", loc="left", fontweight="bold", pad=10)
    ax_c.legend(frameon=False, loc="upper right", ncol=2, fontsize=6.4, columnspacing=0.7, handletextpad=0.35)
    style_ax(ax_c, "y")

    # ------------------------------------------------------------------
    # Panel (d): Four external cohorts & phenotype-only clinical boundary
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 0])

    def tier1_range(sc_name: str) -> str:
        s = tier_df[(tier_df["scope"] == sc_name) & (tier_df["risk_tier"] == "Low risk")]["pct_cases"]
        return f"{s.min():.0f}%–{s.max():.0f}% Tier 1"

    cohort_specs = [
        ("PhenopacketStore", "Pre-diagnosis gene perplexity (min)", f"PhenopacketStore\n(N=2,982)\n{tier1_range('PhenopacketStore')}"),
        ("FGDD", "Pre-diagnosis gene perplexity (min)", f"FGDD\n(N=642)\n{tier1_range('FGDD')}"),
        ("MyGene2", "Pre-diagnosis gene perplexity (min)", f"MyGene2\n(N=145)\n{tier1_range('MyGene2')}"),
        ("RareBench (Phenotype-only)", "Predicted disease gene perplexity", "RareBench\n(N=1,122)\nNo gene input"),
    ]
    x_d = np.array([0.0, 1.0, 2.0, 3.25])
    bw_d = 0.19
    offs_d = np.linspace(-1.5 * bw_d, 1.5 * bw_d, len(MODEL_ORDER))

    for off, (m_lbl, color) in zip(offs_d, MODEL_ORDER):
        vals = [
            float(sig_df[(sig_df["scope"] == sc) & (sig_df["model"] == m_lbl) & (sig_df["signal"] == sig)]["top10_fail_auroc"].iloc[0])
            for sc, sig, _ in cohort_specs
        ]
        for xi, v, idx in zip(x_d + off, vals, range(len(vals))):
            is_phen_only = idx == 3
            ax_d.bar(
                xi,
                v,
                width=bw_d * 0.88,
                color=color,
                alpha=0.48 if is_phen_only else 0.93,
                edgecolor=color if is_phen_only else "white",
                linewidth=0.8 if is_phen_only else 0.5,
                hatch="///" if is_phen_only else None,
                label=m_lbl if idx == 0 else None,
            )
            ax_d.text(xi, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, color="#222222")

    ax_d.axhline(0.50, color="#999999", linestyle=":", linewidth=0.9)
    ax_d.axvline(2.62, color="#777777", linestyle="--", linewidth=0.95)
    ax_d.text(1.0, 0.935, "Gene-anchored perplexity\n(Phenotype + Variant Gene)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1F4E5F")
    ax_d.text(3.25, 0.935, "Predicted disease\n(Phenotype only)", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#666666")

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([lbl for _, _, lbl in cohort_specs], fontsize=7.2)
    ax_d.set_ylim(0.35, 1.12)
    ax_d.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_d.set_ylabel("Case-Level Top-10 Failure AUROC")
    ax_d.set_title("d   External Cohorts & Phenotype-Only Boundary", loc="left", fontweight="bold", pad=10)
    ax_d.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.01), fontsize=6.8)
    style_ax(ax_d, "y")

    # ------------------------------------------------------------------
    # Panel (e): Real Multi-Gene Accuracy Drop & Tier-3 Bystander Hijacking (16,000 LLM calls, N=1,000)
    # ------------------------------------------------------------------
    ax_e = fig.add_subplot(gs[1, 1])
    x_e = np.array([0, 1, 2])
    x_e_lbls = ["1 gene\n(Baseline)", "6 genes\n(+5 bystanders)", "11 genes\n(+10 bystanders)"]

    # Compute 4-model mean and min/max across arms
    def _arm_stats(df_in, col, arms):
        means, los, his = [], [], []
        for a in arms:
            vals = df_in[df_in["arm"] == a][col].to_numpy(dtype=float)
            means.append(float(np.mean(vals)))
            los.append(float(np.min(vals)))
            his.append(float(np.max(vals)))
        return np.array(means), np.array(los), np.array(his)

    t10_rand_m, t10_rand_lo, t10_rand_hi = _arm_stats(mg_acc, "exact_top10", ["baseline_k0", "random_k5", "random_k10"])
    t10_t1_m, t10_t1_lo, t10_t1_hi = _arm_stats(mg_acc, "exact_top10", ["baseline_k0", "tier1_k5", "tier1_k10"])

    # Hijacking rates by true-gene tier under Tier-1 bystanders
    hj_t3 = mg_hj[mg_hj["true_gene_tier"] == "Tier 3 (Blind spot)"]
    hj_t1 = mg_hj[mg_hj["true_gene_tier"] == "Tier 1 (Low risk)"]
    hj_t3_m, hj_t3_lo, hj_t3_hi = _arm_stats(hj_t3, "bystander_hijack_rate", ["baseline_k0", "tier1_k5", "tier1_k10"])
    hj_t1_m, hj_t1_lo, hj_t1_hi = _arm_stats(hj_t1, "bystander_hijack_rate", ["baseline_k0", "tier1_k5", "tier1_k10"])

    ax_e.plot(x_e, t10_rand_m, marker="o", markersize=5.4, linewidth=2.2, color="#1F6F78", label="Top-10 accuracy (Random genes)")
    ax_e.fill_between(x_e, t10_rand_lo, t10_rand_hi, color="#1F6F78", alpha=0.12, edgecolor="none")
    ax_e.plot(x_e, t10_t1_m, marker="s", markersize=5.0, linewidth=2.0, linestyle="--", color="#3B7A57", label="Top-10 accuracy (Tier 1 bystanders)")

    ax_e.plot(x_e, hj_t3_m, marker="^", markersize=5.6, linewidth=2.2, color="#A64B4B", label="Bystander hijacking (Tier 3 true gene)")
    ax_e.fill_between(x_e, hj_t3_lo, hj_t3_hi, color="#A64B4B", alpha=0.14, edgecolor="none")
    ax_e.plot(x_e, hj_t1_m, marker="D", markersize=4.6, linewidth=1.8, linestyle=":", color="#C28538", label="Bystander hijacking (Tier 1 true gene)")
    ax_e.fill_between(x_e, hj_t1_lo, hj_t1_hi, color="#C28538", alpha=0.10, edgecolor="none")

    # Direct clean value annotations at endpoints
    ax_e.text(0.0, t10_rand_m[0] + 2.4, f"{t10_rand_m[0]:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#1F4E5F")
    ax_e.text(2.06, hj_t3_m[2] + 2.0, f"{hj_t3_m[2]:.1f}%", ha="left", va="bottom", fontsize=7.3, fontweight="bold", color="#9E2A2B")
    ax_e.text(2.06, t10_rand_m[2] + 0.5, f"{t10_rand_m[2]:.1f}%", ha="left", va="center", fontsize=7.2, fontweight="bold", color="#1F6F78")
    ax_e.text(2.06, t10_t1_m[2] - 2.4, f"{t10_t1_m[2]:.1f}%", ha="left", va="top", fontsize=7.2, fontweight="bold", color="#3B7A57")
    ax_e.text(2.06, hj_t1_m[2], f"{hj_t1_m[2]:.1f}%", ha="left", va="center", fontsize=7.2, fontweight="bold", color="#8A5A1A")

    ax_e.annotate(
        f"Tier 3 hijacking: {hj_t3_lo[2]:.0f}%–{hj_t3_hi[2]:.0f}%\n(4× higher than Tier 1)",
        xy=(2.0, hj_t3_m[2] - 0.8),
        xytext=(1.22, 20.5),
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        color="#9E2A2B",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FDF2F2", edgecolor="#E2B4B4", linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color="#9E2A2B", lw=1.1),
    )

    ax_e.set_xticks(x_e)
    ax_e.set_xticklabels(x_e_lbls, fontsize=7.5)
    ax_e.set_xlim(-0.22, 2.42)
    ax_e.set_ylim(-2, 74)
    ax_e.set_yticks([0, 15, 30, 45, 60, 75])
    ax_e.set_xlabel("Candidate Gene List Size (Real LLM Inference, N = 1,000)")
    ax_e.set_ylabel("Exact Top-10 Accuracy / Hijacking Rate (%)")
    ax_e.set_title("e   Real Multi-Gene Accuracy Drop & Bystander Hijacking", loc="left", fontweight="bold", pad=10)
    ax_e.legend(frameon=False, loc="upper right", fontsize=6.5, handlelength=2.0)
    style_ax(ax_e, "y")

    # ------------------------------------------------------------------
    # Panel (f): Real-Inference Failure AUROC under Tier-1 Bystanders (Mean Default vs Guardrail & Bounds)
    # ------------------------------------------------------------------
    ax_f = fig.add_subplot(gs[1, 2])
    arms_f = ["baseline_k0", "tier1_k5", "tier1_k10"]
    f_specs = [
        ("two_stage_mean_plus_shortlist_omim", "Combined (Mean ppl + HPO/OMIM)", "#144955", "^", "-", 2.3),
        ("max_across_genes", "Max gene ppl (Tier 1 bound)", "#3B7A57", "s", "--", 1.9),
        ("mean_across_genes", "Mean gene ppl (general default)", "#1F6F78", "o", "-", 2.3),
        ("stage2_shortlist_omim", "Shortlist HPO/OMIM guardrail", "#C28538", "D", "--", 2.0),
        ("min_across_genes", "Min gene ppl (fails under Tier 1)", "#A64B4B", "x", ":", 1.9),
    ]
    for agg_key, agg_lbl, clr, mk, ls, lw in f_specs:
        sub_a = mg_auroc[mg_auroc["aggregation"] == agg_key]
        m_arr, lo_arr, hi_arr = _arm_stats(sub_a, "top10_fail_auroc", arms_f)
        ax_f.plot(x_e, m_arr, marker=mk, markersize=5.2, linewidth=lw, linestyle=ls, color=clr, label=agg_lbl)
        if agg_key in ("two_stage_mean_plus_shortlist_omim", "mean_across_genes", "stage2_shortlist_omim"):
            ax_f.fill_between(x_e, lo_arr, hi_arr, color=clr, alpha=0.11, edgecolor="none")
        y_off = 0.0
        if agg_key == "stage2_shortlist_omim":
            y_off = 0.012
        elif agg_key == "mean_across_genes":
            y_off = -0.015
        ax_f.text(2.06, m_arr[2] + y_off, f"{m_arr[2]:.2f}", va="center", ha="left", fontsize=7.2, fontweight="bold", color=clr)

    ax_f.axhline(0.50, color="#999999", linestyle=":", linewidth=0.9)
    ax_f.text(
        0.96,
        0.22,
        "At 11 genes (Tier 1 bystanders):\nMean ppl stays robust (0.69–0.73) and\nadds +0.08 to +0.10 to OMIM guardrail\n(all DeLong p < $10^{-14}$; Min fails)",
        transform=ax_f.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.5,
        fontweight="bold",
        color="#1F4E5F",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F2F7F8", edgecolor="#B5CDD1", linewidth=0.8),
    )

    ax_f.set_xticks(x_e)
    ax_f.set_xticklabels(x_e_lbls, fontsize=7.5)
    ax_f.set_xlim(-0.22, 2.38)
    ax_f.set_ylim(0.45, 0.96)
    ax_f.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax_f.set_xlabel("Candidate Gene List Size (Tier 1 Bystanders, N = 1,000)")
    ax_f.set_ylabel("Real-Inference Top-10 Failure AUROC")
    ax_f.set_title("f   Real-Inference Risk Detection Under Bystander Hijacking", loc="left", fontweight="bold", pad=10)
    ax_f.legend(frameon=False, loc="upper right", fontsize=6.2, handlelength=2.0)
    style_ax(ax_f, "y")

    for ext, kw in [(".png", {"dpi": 300}), (".pdf", {})]:
        fig.savefig(OUT_PREFIX.with_suffix(ext), bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print(f"Saved upgraded 2x3 Fig. 5 -> {OUT_PREFIX}.png")


if __name__ == "__main__":
    main()
