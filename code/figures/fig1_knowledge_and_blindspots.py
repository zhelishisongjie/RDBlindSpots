"""Consolidated Figure 1: Rare-disease structured knowledge and cross-model systemic blind spots (N = 7,559)."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
SUMMARY_DIR = REPO_ROOT / "data" / "summary_metrics"
OUT_DIR = REPO_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PREFIX = OUT_DIR / "fig1_knowledge_and_blindspots"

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
SHORT_NAMES = {
    "DeepSeek-V4.1-Flash": "DeepSeek\nV4.1-Flash",
    "KIMI-k3.1-pro": "KIMI\nk3.1-pro",
    "Llama 4 Maverick": "Llama 4\nMaverick",
    "Qwen4-max": "Qwen4\nmax",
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
        "axes.titlesize": 11.2,
        "axes.labelsize": 9.6,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.2,
    }
)


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.33, linewidth=0.7, color="#888888")
        ax.set_axisbelow(True)


def draw_corr_heatmap(ax, df_corr, title, show_ylabels=True):
    mat = df_corr.set_index("model")
    labels = [SHORT_NAMES.get(c, c) for c in mat.columns]
    arr = mat.to_numpy(dtype=float)
    im = ax.imshow(arr, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="equal")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
            txt_color = "white" if val > 0.58 else "#1A1A1A"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.0, fontweight="bold" if i != j else "normal", color=txt_color)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.4)
    if show_ylabels:
        ax.set_yticklabels(labels, fontsize=7.4)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=9.2, fontweight="bold", pad=7)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def main():
    perf_df = pd.read_excel(SUMMARY_DIR / "all_models_performance_metrics.xlsx", sheet_name="overall_performance").set_index("model_slug").loc[MODELS]
    dks_sheets = {slug: pd.read_excel(SUMMARY_DIR / "all_models_dks_and_states.xlsx", sheet_name=slug, usecols=["dks_pooled_balanced"]) for slug in MODELS}
    cross_path = SUMMARY_DIR / "cross_model_comparison.xlsx"
    dks_corr = pd.read_excel(cross_path, sheet_name="dks_spearman_corr")
    gene_ppl_corr = pd.read_excel(cross_path, sheet_name="gene_ppl_spearman_corr")
    overall_ppl_corr = pd.read_excel(cross_path, sheet_name="ppl_spearman_corr")
    cons_df = pd.read_excel(cross_path, sheet_name="consensus_counts")

    fig = plt.figure(figsize=(16.8, 10.4), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.40)

    # Top row: Panel a (left) + Panel b (right)
    gs_top = gs[0].subgridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.22)
    ax_a = fig.add_subplot(gs_top[0])
    ax_b = fig.add_subplot(gs_top[1])

    metric_specs = [
        ("Phenotype\nPrecision", "phen_macro_precision"),
        ("Phenotype\nRecall", "phen_macro_recall"),
        ("Phenotype\nMacro F1", "phen_macro_f1"),
        ("Phenotype\nAny-Hit", "phen_any_hit"),
        ("Gene\nPrecision", "gene_macro_precision"),
        ("Gene\nRecall", "gene_macro_recall"),
        ("Gene\nMacro F1", "gene_macro_f1"),
        ("Gene\nExact Match", "gene_exact_match"),
        ("Gene\nAny-Hit", "gene_any_hit"),
    ]
    x = np.arange(len(metric_specs))
    width = 0.19
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(MODELS))

    for offset, slug in zip(offsets, MODELS):
        vals = [float(perf_df.loc[slug, col]) for _, col in metric_specs]
        bars = ax_a.bar(x + offset, vals, width=width * 0.90, color=MODEL_COLORS[slug], edgecolor="white", linewidth=0.5, label=MODEL_LABELS[slug])
        for b, v in zip(bars, vals):
            ax_a.text(
                b.get_x() + b.get_width() / 2,
                v + 0.014,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.3,
                color="#222222",
                rotation=90,
            )

    ax_a.axvline(3.5, ymin=0.0, ymax=0.88, color="#999999", linestyle=":", linewidth=1.1)
    ax_a.text(1.5, 1.07, "Phenotype Prediction (HPO)", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#256B72")
    ax_a.text(6.0, 1.07, "Causal Gene Prediction (NCBI Gene)", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#7E4F37")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for lbl, _ in metric_specs], fontsize=7.9)
    ax_a.set_ylim(0, 1.25)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylabel("Score / Rate")
    ax_a.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.50, 1.03), fontsize=7.8, columnspacing=1.0)
    ax_a.set_title("a   Structured Rare-Disease Knowledge Across 7,559 Disorders", loc="left", fontweight="bold", pad=12)
    style_ax(ax_a, "y")

    # Panel b: Pooled Balanced DKS violin + box
    positions = np.arange(1, len(MODELS) + 1)
    data_list = [dks_sheets[s]["dks_pooled_balanced"].dropna().to_numpy() for s in MODELS]
    parts = ax_b.violinplot(data_list, positions=positions, widths=0.66, showmeans=False, showmedians=False, showextrema=False)
    for body, slug in zip(parts["bodies"], MODELS):
        body.set_facecolor(MODEL_COLORS[slug])
        body.set_edgecolor("none")
        body.set_alpha(0.32)
    bp = ax_b.boxplot(
        data_list,
        positions=positions,
        widths=0.22,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111111", linewidth=1.7),
        whiskerprops=dict(color="#444444", linewidth=1.0),
        capprops=dict(color="#444444", linewidth=1.0),
        boxprops=dict(linewidth=1.0, edgecolor="#333333"),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("white")
        patch.set_alpha(0.95)
    for pos, arr, slug in zip(positions, data_list, MODELS):
        mu = float(np.mean(arr))
        ax_b.scatter([pos], [mu], marker="D", s=38, color=MODEL_COLORS[slug], edgecolor="white", linewidth=0.7, zorder=5)
        ax_b.text(pos, 3.22, f"{mu:+.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=MODEL_COLORS[slug])
    ax_b.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    ax_b.set_xticks(positions)
    ax_b.set_xticklabels([MODEL_LABELS[s].replace("DeepSeek-V4.1-Flash", "DeepSeek\nV4.1-Flash").replace("Llama 4 Maverick", "Llama 4\nMaverick") for s in MODELS], fontsize=8.0)
    ax_b.set_ylim(-2.45, 3.72)
    ax_b.set_ylabel("Pooled Balanced DKS (z-score)")
    ax_b.set_title("b   Disease Knowledge Score on Shared Scale", loc="left", fontweight="bold", pad=12)
    style_ax(ax_b, "y")

    # Bottom row: Panel c (3 heatmaps + cbar) + Panel d (consensus bar)
    gs_bot = gs[1].subgridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.24)
    gs_heat = gs_bot[0].subgridspec(1, 4, width_ratios=[1, 1, 1, 0.07], wspace=0.14)
    ax_h1 = fig.add_subplot(gs_heat[0])
    ax_h2 = fig.add_subplot(gs_heat[1])
    ax_h3 = fig.add_subplot(gs_heat[2])
    cax = fig.add_subplot(gs_heat[3])
    ax_d = fig.add_subplot(gs_bot[1])

    im1 = draw_corr_heatmap(ax_h1, dks_corr, "Balanced DKS\n(High agreement)", show_ylabels=True)
    draw_corr_heatmap(ax_h2, gene_ppl_corr, "Gene perplexity\n(High agreement)", show_ylabels=False)
    draw_corr_heatmap(ax_h3, overall_ppl_corr, "Overall perplexity\n(Model-specific)", show_ylabels=False)
    cbar = fig.colorbar(im1, cax=cax)
    cbar.set_label("Spearman ρ", fontsize=8.6)
    cbar.ax.tick_params(labelsize=7.8)
    ax_h1.text(-0.22, 1.18, "c   Cross-Model Agreement Across 7,559 Diseases", transform=ax_h1.transAxes, fontsize=11.2, fontweight="bold", ha="left", va="bottom")

    ks = cons_df["n_models_matching"].to_numpy()
    counts = cons_df["Gene_F1_Zero_diseases"].to_numpy()
    pcts = counts / counts.sum() * 100.0
    bar_colors = ["#2E7D63", "#73A580", "#BDBDBD", "#D4886A", "#A64B4B"]
    bars = ax_d.bar(ks, counts, width=0.62, color=bar_colors, edgecolor="white", linewidth=0.9)
    for b, c, p in zip(bars, counts, pcts):
        ax_d.text(b.get_x() + b.get_width() / 2, c + 65, f"{c:,}\n({p:.1f}%)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax_d.set_xticks(ks)
    ax_d.set_xticklabels(["0 / 4\n(All 4 hit)", "1 / 4", "2 / 4\n(Mixed)", "3 / 4", "4 / 4\n(All 4 fail)"], fontsize=8.1)
    ax_d.set_ylim(0, max(counts) * 1.24)
    ax_d.set_xlabel("Models with Complete Gene Recall Failure (Gene F1 = 0)")
    ax_d.set_ylabel("Number of Rare Diseases (N = 7,559)")
    ax_d.set_title("d   Shared Gene Blind Spots Across All Four Models", loc="left", fontweight="bold", pad=12)
    style_ax(ax_d, "y")

    for ext, kw in [(".png", {"dpi": 300}), (".pdf", {}), (".tif", {"dpi": 300})]:
        fig.savefig(OUT_PREFIX.with_suffix(ext), bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print(f"Saved Fig. 1 -> {OUT_PREFIX}.png")


if __name__ == "__main__":
    main()
