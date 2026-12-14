"""Supplementary Figure 4 (2x2, 4-panel NC layout): Sensitivity checks for gene-anchored
risk stratification, two-stage verification mechanics, and per-cohort multi-candidate gene
distractor breakdown across all 4 genomic scopes.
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
OUT_PREFIX = OUT_DIR / "supp_fig4_patient_risk_sensitivity"

MODEL_ORDER = [
    ("Qwen4-max", "#1F6F78"),
    ("KIMI-k3.1-pro", "#3B7A57"),
    ("DeepSeek-V4.1-Flash", "#C28538"),
    ("Llama 4 Maverick", "#A64B4B"),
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
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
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
    sens_df = pd.read_excel(xl_path, sheet_name="known_gene_sensitivity")
    tier_df = pd.read_excel(xl_path, sheet_name="three_risk_tiers")
    omim_df = pd.read_excel(xl_path, sheet_name="omim_verification_breakdown")
    mg_path = SUMMARY_DIR / "multigene_real_inference_analysis.xlsx"
    mg_auroc = pd.read_excel(mg_path, sheet_name="real_multigene_auroc")

    fig, axes = plt.subplots(2, 2, figsize=(18.0, 10.6), dpi=300)
    plt.subplots_adjust(hspace=0.40, wspace=0.38)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    bw = 0.19
    offs = np.linspace(-1.5 * bw, 1.5 * bw, len(MODEL_ORDER))

    # ------------------------------------------------------------------
    # Panel (a): Three gene-anchored tiers pooled across ALL 3,769 genomic cases
    # ------------------------------------------------------------------
    pg_tier = tier_df[tier_df["scope"] == "ALL_Phenotype+Gene"]
    tiers = [
        ("Low risk", "Tier 1\n(Low risk)"),
        ("Moderate risk", "Tier 2\n(Moderate)"),
        ("High risk", "Tier 3\n(Gene blind spot)"),
    ]
    x_a = np.arange(len(tiers))
    for off, (m_lbl, color) in zip(offs, MODEL_ORDER):
        sub = pg_tier[pg_tier["model"] == m_lbl].set_index("risk_tier")
        t1 = [float(sub.loc[t, "exact_top1"]) for t, _ in tiers]
        t10 = [float(sub.loc[t, "exact_top10"]) for t, _ in tiers]
        ax_a.bar(x_a + off, t10, width=bw * 0.90, color=color, alpha=0.25, edgecolor=color, linewidth=0.8)
        ax_a.bar(x_a + off, t1, width=bw * 0.90, color=color, alpha=0.95, edgecolor="white", linewidth=0.5, label=m_lbl)
        for xi, v1, v10 in zip(x_a + off, t1, t10):
            ax_a.text(xi, v10 + 1.4, f"{v10:.0f}", ha="center", va="bottom", fontsize=6.8, color="#444444")
            if v1 >= 15:
                ax_a.text(xi, v1 - 2.0, f"{v1:.0f}", ha="center", va="top", fontsize=6.8, color="white", fontweight="bold")
            else:
                ax_a.text(xi, v1 / 2.0, f"{v1:.0f}", ha="center", va="center", fontsize=6.4, color="white", fontweight="bold")
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([lbl for _, lbl in tiers])
    ax_a.set_ylim(0, 114)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_ylabel("Exact MONDO Top-1 (solid) & Top-10 (shaded) (%)")
    ax_a.set_title("a   Gene-Anchored Tiers Across All Genomic Cases (N = 3,769)", loc="left", fontweight="bold", pad=10)
    ax_a.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.01), fontsize=7.2)
    style_ax(ax_a, "y")

    # ------------------------------------------------------------------
    # Panel (b): Known-gene & single-disease-gene sensitivity (PhenopacketStore)
    # ------------------------------------------------------------------
    ps_sens = sens_df[sens_df["scope"] == "PhenopacketStore"]
    specs_b = [
        ("All known genes (n_dis >= 1)", "Pre-diagnosis gene perplexity (min)", "Gene ppl\n(min)"),
        ("All known genes (n_dis >= 1)", "Pre-diagnosis recalled disease count", "Recalled\ndisease count"),
        ("All known genes (n_dis >= 1)", "Pre-diagnosis gene perplexity (mean)", "Gene ppl\n(mean)"),
        ("All known genes (n_dis >= 1)", "Pre-diagnosis phenotype perplexity (min)", "Phenotype\nppl (min)"),
        ("All known genes (n_dis >= 1)", "Pre-diagnosis overall perplexity (min)", "Overall\nppl (min)"),
        ("Single-disease genes (n_dis == 1)", "Pre-diagnosis gene perplexity (min)", "Single-disease\ngenes (n = 1)"),
    ]
    x_b = np.array([0.0, 1.12, 2.24, 3.36, 4.48, 5.95])
    bw_b = 0.21
    offs_b = np.linspace(-1.5 * bw_b, 1.5 * bw_b, len(MODEL_ORDER))
    for off, (m_lbl, color) in zip(offs_b, MODEL_ORDER):
        sub_m = ps_sens[ps_sens["model"] == m_lbl]
        for xi, (sub_k, sig_k, _), idx in zip(x_b + off, specs_b, range(len(specs_b))):
            val = float(sub_m[(sub_m["subset"] == sub_k) & (sub_m["signal"] == sig_k)]["top10_fail_auroc"].iloc[0])
            is_single = idx == 5
            ax_b.bar(
                xi,
                val,
                width=bw_b * 0.86,
                color=color,
                alpha=0.58 if is_single else 0.93,
                edgecolor=color if is_single else "white",
                linewidth=0.8 if is_single else 0.5,
                hatch="///" if is_single else None,
                label=m_lbl if idx == 0 else None,
            )
            ax_b.text(xi, val + 0.011, f"{val:.2f}", ha="center", va="bottom", fontsize=5.8, color="#222222")

    ax_b.axhline(0.50, color="#999999", linestyle=":", linewidth=0.9)
    ax_b.axvline(5.22, color="#777777", linestyle="--", linewidth=0.9)
    ax_b.text(2.24, 0.905, "All known genes (n ≥ 1)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1F4E5F")
    ax_b.text(5.95, 0.905, "Single-disease\ngenes only", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#555555")
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(
        [
            "Gene\nperplexity\n(lowest)",
            "Recalled\ndisease\ncount",
            "Gene\nperplexity\n(mean)",
            "Phenotype\nperplexity\n(lowest)",
            "Overall\nperplexity\n(lowest)",
            "Gene\nperplexity\n(n = 1 only)",
        ],
        fontsize=7.0,
    )
    ax_b.set_ylim(0.40, 1.03)
    ax_b.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_b.set_ylabel("Top-10 Failure AUROC (PhenopacketStore)")
    ax_b.set_title("b   Known-Gene & Single-Disease Sensitivity", loc="left", fontweight="bold", pad=10)
    ax_b.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.01), fontsize=7.0)
    style_ax(ax_b, "y")

    # ------------------------------------------------------------------
    # Panel (c): Input-gene compliance across Tiers & post-HPO/OMIM residual errors
    # ------------------------------------------------------------------
    ps_tier = tier_df[tier_df["scope"] == "PhenopacketStore"]
    ps_omim = omim_df[omim_df["scope"] == "PhenopacketStore"]

    x_c = np.array([0.0, 1.0, 2.0, 3.35, 4.35])
    bw_c = 0.19
    offs_c = np.linspace(-1.5 * bw_c, 1.5 * bw_c, len(MODEL_ORDER))
    for off, (m_lbl, color) in zip(offs_c, MODEL_ORDER):
        t_sub = ps_tier[ps_tier["model"] == m_lbl].set_index("risk_tier")
        o_sub = ps_omim[ps_omim["model"] == m_lbl].set_index("subgroup")
        vals_left = [
            float(t_sub.loc["Low risk", "omim_match_rate"]),
            float(t_sub.loc["Moderate risk", "omim_match_rate"]),
            float(t_sub.loc["High risk", "omim_match_rate"]),
        ]
        vals_right = [
            float(o_sub.loc["HPO/OMIM match, single-disease gene (n=1)", "exact_top1"]),
            float(o_sub.loc["HPO/OMIM match, multi-disease gene (n>=2)", "exact_top1"]),
        ]
        all_vals = vals_left + vals_right
        for xi, v, idx in zip(x_c + off, all_vals, range(len(all_vals))):
            is_right = idx >= 3
            ax_c.bar(
                xi,
                v,
                width=bw_c * 0.88,
                color=color,
                alpha=0.55 if is_right else 0.93,
                edgecolor=color if is_right else "white",
                linewidth=0.8 if is_right else 0.5,
                hatch="///" if is_right else None,
                label=m_lbl if idx == 0 else None,
            )
            ax_c.text(xi, v + 1.4, f"{v:.0f}", ha="center", va="bottom", fontsize=6.4, color="#222222")

    ax_c.axvline(2.68, color="#777777", linestyle="--", linewidth=0.95)
    ax_c.text(1.0, 111.0, "HPO/OMIM input-gene compliance (%)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1F4E5F")
    ax_c.text(3.85, 111.0, "Post-HPO/OMIM\nExact Top-1 (%)", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#555555")
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(
        [
            "Tier 1\n(Low risk)",
            "Tier 2\n(Moderate)",
            "Tier 3\n(Blind spot)",
            "Single-disease\ngene (n = 1)",
            "Multi-disease\ngene (n ≥ 2)",
        ],
        fontsize=7.3,
    )
    ax_c.set_ylim(0, 132)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_ylabel("Percentage (%)")
    ax_c.set_title("c   Input-Gene Compliance & Post-Verification Errors", loc="left", fontweight="bold", pad=10)
    ax_c.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 1.01), fontsize=7.0)
    style_ax(ax_c, "y")

    # ------------------------------------------------------------------
    # Panel (d): Real multi-gene inference AUROC heatmap (16,000 LLM calls, all 4 models x 5 arms)
    # ------------------------------------------------------------------
    arm_cols = [
        ("baseline_k0", "1 gene\n(Baseline)"),
        ("random_k5", "6 genes\n(Random)"),
        ("random_k10", "11 genes\n(Random)"),
        ("tier1_k5", "6 genes\n(Tier 1)"),
        ("tier1_k10", "11 genes\n(Tier 1)"),
    ]
    row_specs = [
        ("Qwen4-max", "two_stage_mean_plus_shortlist_omim", "Qwen4-max · Combined (Mean+OMIM)"),
        ("KIMI-k3.1-pro", "two_stage_mean_plus_shortlist_omim", "KIMI-k3.1-pro · Combined (Mean+OMIM)"),
        ("DeepSeek-V4.1-Flash", "two_stage_mean_plus_shortlist_omim", "DeepSeek · Combined (Mean+OMIM)"),
        ("Llama 4 Maverick", "two_stage_mean_plus_shortlist_omim", "Llama 4 · Combined (Mean+OMIM)"),
        ("Qwen4-max", "mean_across_genes", "Qwen4-max · Mean PPL (default)"),
        ("KIMI-k3.1-pro", "mean_across_genes", "KIMI-k3.1-pro · Mean PPL (default)"),
        ("DeepSeek-V4.1-Flash", "mean_across_genes", "DeepSeek · Mean PPL (default)"),
        ("Llama 4 Maverick", "mean_across_genes", "Llama 4 · Mean PPL (default)"),
        ("Qwen4-max", "stage2_shortlist_omim", "Qwen4-max · Shortlist OMIM guardrail"),
        ("Qwen4-max", "max_across_genes", "Qwen4-max · Max PPL (saturates random)"),
        ("Qwen4-max", "min_across_genes", "Qwen4-max · Min PPL (fails Tier 1)"),
    ]
    mat = np.zeros((len(row_specs), len(arm_cols)), dtype=float)
    for r_i, (m_lbl, ag, _) in enumerate(row_specs):
        sub = mg_auroc[(mg_auroc["model"] == m_lbl) & (mg_auroc["aggregation"] == ag)].set_index("arm")
        for c_i, (a_key, _) in enumerate(arm_cols):
            mat[r_i, c_i] = float(sub.loc[a_key, "top10_fail_auroc"])

    im = ax_d.imshow(mat, cmap="YlGnBu", vmin=0.48, vmax=0.89, aspect="auto")
    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            v = mat[r_i, c_i]
            tc = "white" if v >= 0.72 else "#1A1A1A"
            ax_d.text(c_i, r_i, f"{v:.3f}", ha="center", va="center", fontsize=7.2, fontweight="bold" if c_i in (0, 4) else "normal", color=tc)

    ax_d.axhline(3.5, color="white", linewidth=2.2)
    ax_d.axhline(7.5, color="white", linewidth=2.2)
    ax_d.axhline(8.5, color="white", linewidth=2.2)
    ax_d.set_xticks(range(len(arm_cols)))
    ax_d.set_xticklabels([lbl for _, lbl in arm_cols], fontsize=7.5)
    ax_d.set_yticks(range(len(row_specs)))
    ax_d.set_yticklabels([lbl for _, _, lbl in row_specs], fontsize=7.1)
    ax_d.set_xlabel("Real Multi-Gene Candidate List Setting (1,000 PhenopacketStore Cases)")
    ax_d.set_title("d   Real Multi-Gene Inference Top-10 Failure AUROC (16,000 Calls)", loc="left", fontweight="bold", pad=10)
    cbar = fig.colorbar(im, ax=ax_d, fraction=0.042, pad=0.02)
    cbar.set_label("Real-Inference Top-10 Failure AUROC", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.2)
    for sp in ax_d.spines.values():
        sp.set_visible(False)

    for ext, kw in [(".png", {"dpi": 300}), (".pdf", {}), (".tif", {"dpi": 300})]:
        fig.savefig(OUT_PREFIX.with_suffix(ext), bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print(f"Saved upgraded 2x2 Supp. Fig. 4 -> {OUT_PREFIX}.png")


if __name__ == "__main__":
    main()
