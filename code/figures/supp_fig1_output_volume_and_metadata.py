"""Supplementary Figure 1: Upstream output volume, unmapped mention rates, and consensus metadata medians."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
SUMMARY_DIR = REPO_ROOT / "data" / "summary_metrics"
FEAT_DIR = REPO_ROOT / "data" / "benchmarks"
OUT_DIR = REPO_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PREFIX = OUT_DIR / "supp_fig1_output_volume_and_metadata"

MODELS = ["qwen4-max", "kimi-k3.1-pro", "deepseek-v4-flash", "llama-4-maverick"]
MODEL_LABELS = {
    "qwen4-max": "Qwen4-max",
    "kimi-k3.1-pro": "KIMI-k3.1-pro",
    "deepseek-v4-flash": "DeepSeek-V4.1-Flash",
    "llama-4-maverick": "Llama 4 Maverick",
}
MODEL_COLORS = {
    "qwen4-max": "#1F6F78",
    "kimi-k3.1-pro": "#3B7A57",
    "deepseek-v4-flash": "#C28538",
    "llama-4-maverick": "#A64B4B",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#1A1A1A",
        "axes.titlesize": 11.0,
        "axes.labelsize": 9.4,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.0,
    }
)


def style_ax(ax, grid_axis="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.33, linewidth=0.7, color="#888888")
        ax.set_axisbelow(True)


def main():
    perf_df = pd.read_excel(SUMMARY_DIR / "all_models_performance_metrics.xlsx", sheet_name="overall_performance").set_index("model_slug").loc[MODELS]
    all_dis = pd.read_excel(SUMMARY_DIR / "cross_model_comparison.xlsx", sheet_name="all_diseases_cross_model", usecols=["disease_id", "n_models_gene_zero"])
    meta = pd.read_csv(FEAT_DIR / "disease_meta_features.csv").drop_duplicates(subset=["disease_id"], keep="first")
    merged = all_dis.merge(meta, on="disease_id", how="left")
    merged["consensus_group"] = np.where(
        merged["n_models_gene_zero"] == 0,
        "All 4 Hit",
        np.where(merged["n_models_gene_zero"] == 4, "All 4 Fail (F1=0)", "Mixed (1–3 Fail)"),
    )

    fig = plt.figure(figsize=(16.0, 6.2), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.12], wspace=0.30)

    # Panel (a): Output volume & unmapped mention rates
    sub_gs = gs[0].subgridspec(2, 1, hspace=0.58)
    top_gs = sub_gs[0].subgridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.14)
    ax_a1 = fig.add_subplot(top_gs[0])
    ax_a2 = fig.add_subplot(top_gs[1], sharey=ax_a1)
    ax_a3 = fig.add_subplot(sub_gs[1])

    y_pos = np.arange(len(MODELS))
    avg_phens = [float(perf_df.loc[s, "avg_pred_phenotypes"]) for s in MODELS]
    avg_genes = [float(perf_df.loc[s, "avg_pred_genes"]) for s in MODELS]
    colors = [MODEL_COLORS[s] for s in MODELS]

    ax_a1.barh(y_pos, avg_phens, height=0.58, color=colors, edgecolor="white")
    ax_a1.axvline(23.26, color="#253244", linestyle="--", linewidth=1.1)
    ax_a1.text(22.4, 2.75, "Ref\n23.3", ha="right", va="center", fontsize=7.4, color="#253244", fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#CCCCCC"))
    for yp, v in zip(y_pos, avg_phens):
        ax_a1.text(v + 0.55, yp, f"{v:.1f}", va="center", ha="left", fontsize=8.0, fontweight="bold")
    ax_a1.set_yticks(y_pos)
    ax_a1.set_yticklabels([MODEL_LABELS[s] for s in MODELS])
    ax_a1.invert_yaxis()
    ax_a1.set_xlim(0, 30.5)
    ax_a1.set_xlabel("Mean Phenotypes / Disease", fontsize=8.6)
    ax_a1.set_title("a   Output Volume and Unmapped Mention Rates", loc="left", fontweight="bold", pad=10)
    style_ax(ax_a1, "x")

    ax_a2.barh(y_pos, avg_genes, height=0.58, color=colors, edgecolor="white")
    ax_a2.axvline(1.37, color="#253244", linestyle="--", linewidth=1.1)
    ax_a2.annotate(
        "Ref 1.4",
        xy=(1.40, 3.32),
        xytext=(4.35, 3.0),
        ha="center",
        va="center",
        fontsize=7.4,
        color="#253244",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#CCCCCC"),
        arrowprops=dict(arrowstyle="->", color="#253244", lw=0.85, connectionstyle="arc3,rad=-0.12"),
    )
    for yp, v in zip(y_pos, avg_genes):
        ax_a2.text(v + 0.12, yp, f"{v:.2f}", va="center", ha="left", fontsize=8.0, fontweight="bold")
    plt.setp(ax_a2.get_yticklabels(), visible=False)
    ax_a2.tick_params(axis="y", length=0)
    ax_a2.set_xlim(0, 5.7)
    ax_a2.set_xlabel("Mean Genes / Disease", fontsize=8.6)
    style_ax(ax_a2, "x")

    unmapped_phen = [float(perf_df.loc[s, "unmapped_phenotype_rate"]) * 100.0 for s in MODELS]
    unmapped_gene = [float(perf_df.loc[s, "unmapped_gene_rate"]) * 100.0 for s in MODELS]
    bar_h = 0.34
    bp = ax_a3.barh(y_pos - bar_h / 2, unmapped_phen, height=bar_h, color="#256B72", edgecolor="white", label="Unmapped phenotypes (HPO)")
    bg = ax_a3.barh(y_pos + bar_h / 2, unmapped_gene, height=bar_h, color="#A65E38", edgecolor="white", label="Unmapped genes (HGNC / NCBI)")
    for b, v in zip(bp, unmapped_phen):
        ax_a3.text(v + 0.14, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#1C5258")
    for b, v in zip(bg, unmapped_gene):
        ax_a3.text(v + 0.14, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#7E4528")
    ax_a3.set_yticks(y_pos)
    ax_a3.set_yticklabels([MODEL_LABELS[s] for s in MODELS])
    ax_a3.invert_yaxis()
    ax_a3.set_xlim(0, 11.6)
    ax_a3.set_xlabel("Unmapped Mention Rate (%)")
    ax_a3.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=7.8)
    style_ax(ax_a3, "x")

    # Panel (b): External metadata signatures across consensus tiers
    ax_b = fig.add_subplot(gs[1])
    groups = ["All 4 Hit", "Mixed (1–3 Fail)", "All 4 Fail (F1=0)"]
    grp_colors = {"All 4 Hit": "#2E7D63", "Mixed (1–3 Fail)": "#D9A441", "All 4 Fail (F1=0)": "#A64B4B"}
    metrics_b = [
        ("Disease PubMed\n(median)", "disease_pubmed_count", "{:.0f}", False),
        ("Causal Gene PubMed\n(median)", "gene_pubmed_count_max", "{:.0f}", False),
        ("Disease Age\n(2026 − first year)", "disease_first_pub_year", "{:.0f}y", True),
        ("Subtype Number\n(median, if numbered)", "subtype_number", "#{:.0f}", False),
        ("MONDO Synonyms\n(median)", "mondo_synonym_count", "{:.0f}", False),
    ]
    med_table, grp_n = {}, {}
    for g in groups:
        sub = merged[merged["consensus_group"] == g]
        grp_n[g] = len(sub)
        med_table[g] = {}
        for _, col, _, _ in metrics_b:
            s = sub[col].dropna()
            if col == "subtype_number":
                s = s[s > 0]
            med_table[g][col] = float(s.median()) if len(s) else 0.0

    y_m = np.arange(len(metrics_b))
    bh = 0.25
    for idx_g, gname in enumerate(groups):
        offset = (idx_g - 1) * bh
        norm_vals, raw_labels = [], []
        for _, col, fmt, is_year in metrics_b:
            if is_year:
                vals_all = [2026.0 - med_table[gg][col] for gg in groups]
                v = 2026.0 - med_table[gname][col]
                norm_vals.append(v / max(vals_all) if max(vals_all) > 0 else 0.0)
                raw_labels.append(f"{v:.0f}y ({int(med_table[gname][col])})")
            else:
                vals_all = [med_table[gg][col] for gg in groups]
                v = med_table[gname][col]
                norm_vals.append(v / max(vals_all) if max(vals_all) > 0 else 0.0)
                raw_labels.append(fmt.format(v))
        bars = ax_b.barh(y_m + offset, norm_vals, height=bh * 0.88, color=grp_colors[gname], edgecolor="white", label=f"{gname} (n={grp_n[gname]:,})")
        for b, rl in zip(bars, raw_labels):
            ax_b.text(b.get_width() + 0.02, b.get_y() + b.get_height() / 2, rl, va="center", ha="left", fontsize=8.0, color="#222222")

    ax_b.set_yticks(y_m)
    ax_b.set_yticklabels([m[0] for m in metrics_b])
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 1.32)
    ax_b.set_xlabel("Relative Magnitude (Scaled to Group Maximum; Medians Annotated)")
    ax_b.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.48, -0.15), fontsize=7.8)
    ax_b.set_title("b   Disease Metadata Signatures Across Consensus Groups", loc="left", fontweight="bold", pad=10)
    style_ax(ax_b, "x")

    for ext, kw in [(".png", {"dpi": 300}), (".pdf", {})]:
        fig.savefig(OUT_PREFIX.with_suffix(ext), bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print(f"Saved Supp. Fig. 1 -> {OUT_PREFIX}.png")


if __name__ == "__main__":
    main()
