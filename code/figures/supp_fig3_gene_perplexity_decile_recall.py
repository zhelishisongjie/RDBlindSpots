"""Supplementary Figure 3: Causal gene recall across deciles of gene perplexity versus overall perplexity."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
SUMMARY_DIR = REPO_ROOT / "data" / "summary_metrics"
OUT_DIR = REPO_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PREFIX = OUT_DIR / "supp_fig3_gene_perplexity_decile_recall"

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


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.33, linewidth=0.7, color="#888888")
    ax.set_axisbelow(True)


def main():
    dks_path = SUMMARY_DIR / "all_models_dks_and_states.xlsx"
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.4, 5.2), dpi=300, sharey=True)
    plt.subplots_adjust(wspace=0.18)

    d_x = np.arange(1, 11)
    for slug in MODELS:
        df = pd.read_excel(dks_path, sheet_name=slug, usecols=["gene_corpus_ppl", "overall_corpus_ppl", "gene_any_hit"])
        df_g = df.dropna(subset=["gene_corpus_ppl", "gene_any_hit"]).copy()
        df_g["dec"] = pd.qcut(df_g["gene_corpus_ppl"].rank(method="first"), 10, labels=range(1, 11)).astype(int)
        rates_g = [df_g.loc[df_g["dec"] == d, "gene_any_hit"].mean() * 100.0 for d in range(1, 11)]
        ax_a.plot(d_x, rates_g, marker="s", markersize=5.0, linewidth=2.1, color=MODEL_COLORS[slug], label=MODEL_LABELS[slug])

        df_o = df.dropna(subset=["overall_corpus_ppl", "gene_any_hit"]).copy()
        df_o["dec"] = pd.qcut(df_o["overall_corpus_ppl"].rank(method="first"), 10, labels=range(1, 11)).astype(int)
        rates_o = [df_o.loc[df_o["dec"] == d, "gene_any_hit"].mean() * 100.0 for d in range(1, 11)]
        ax_b.plot(d_x, rates_o, marker="o", markersize=5.0, linewidth=2.0, linestyle="--", color=MODEL_COLORS[slug], label=MODEL_LABELS[slug])

    for ax, title, xlabel in [
        (ax_a, "a   Causal Gene Recall by Gene Perplexity Decile", "Gene Perplexity Decile (D1 = Lowest → D10 = Highest)"),
        (ax_b, "b   Causal Gene Recall by Overall Perplexity Decile", "Overall Perplexity Decile (D1 = Lowest → D10 = Highest)"),
    ]:
        ax.set_xticks(d_x)
        ax.set_xticklabels([f"D{i}" for i in d_x])
        ax.set_ylim(0, 106)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontweight="bold", pad=10)
        ax.legend(frameon=False, loc="lower left" if ax is ax_b else "upper right", fontsize=8.0)
        style_ax(ax)

    ax_a.set_ylabel("Causal Gene Any-Hit Rate Across 7,559 Diseases (%)")

    for ext, kw in [(".png", {"dpi": 300}), (".pdf", {})]:
        fig.savefig(OUT_PREFIX.with_suffix(ext), bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print(f"Saved Supp. Fig. 3 -> {OUT_PREFIX}.png")


if __name__ == "__main__":
    main()
