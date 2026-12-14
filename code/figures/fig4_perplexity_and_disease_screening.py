"""Consolidated Figure 4 (6-panel 2x3): Perplexity alignment, pre-deployment disease screening, and cross-modality linkage."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
SUMMARY_DIR = REPO_ROOT / "data" / "summary_metrics"
OUT_DIR = REPO_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PREFIX = OUT_DIR / "fig4_perplexity_and_disease_screening"

MODELS = ["qwen4-max", "kimi-k3.1-pro", "deepseek-v4-flash", "llama-4-maverick"]
MODEL_ORDER = [
    ("Qwen4-max", "qwen4-max", "Qwen4-max", "#1F6F78"),
    ("KIMI-k3.1-pro", "kimi-k3.1-pro", "KIMI-k3.1-pro", "#3B7A57"),
    ("DeepSeek-V4.1-Flash-1017", "deepseek-v4-flash", "DeepSeek-V4.1-Flash", "#C28538"),
    ("Llama 4 Maverick", "llama-4-maverick", "Llama 4 Maverick", "#A64B4B"),
]
MODEL_LABELS = {slug: lbl for _, slug, lbl, _ in MODEL_ORDER}
MODEL_COLORS = {slug: col for _, slug, _, col in MODEL_ORDER}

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
        "axes.labelsize": 9.1,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.3,
    }
)


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.33, linewidth=0.7, color="#888888")
        ax.set_axisbelow(True)


def main():
    perf_df = pd.read_excel(SUMMARY_DIR / "all_models_performance_metrics.xlsx", sheet_name="overall_performance").set_index("model_slug").loc[MODELS]
    dks_path = SUMMARY_DIR / "all_models_dks_and_states.xlsx"
    diag_path = SUMMARY_DIR / "downstream_diagnosis_analysis.xlsx"
    dks_sheets = {
        s: pd.read_excel(
            dks_path,
            sheet_name=s,
            usecols=["MONDO_id", "dks_balanced", "gene_dks", "gene_f1", "overall_corpus_ppl", "gene_corpus_ppl", "gene_ppl_pct"],
        )
        for s in MODELS
    }
    linked_df = pd.read_excel(diag_path, sheet_name="disease_level_linked")
    corr_df = pd.read_excel(diag_path, sheet_name="disease_level_correlations")
    ps_linked = linked_df[linked_df["cohort"] == "PhenopacketStore"].copy()

    fig = plt.figure(figsize=(19.0, 10.6), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.06], width_ratios=[1.0, 1.04, 1.12], hspace=0.42, wspace=0.38)

    # Panel (a): Spearman rho by task
    ax_a = fig.add_subplot(gs[0, 0])
    y = np.arange(len(MODELS))
    h = 0.25
    specs = [
        ("Phenotype perplexity", "spearman_phen_ppl_vs_phen_dks", "#9AB5B8"),
        ("Overall perplexity", "spearman_ppl_vs_dks_balanced", "#C28538"),
        ("Gene perplexity", "spearman_gene_ppl_vs_gene_dks", "#1F4E5F"),
    ]
    for offset, (lbl, col, clr) in zip([-h, 0.0, h], specs):
        vals = [abs(float(perf_df.loc[s, col])) for s in MODELS]
        raw_vals = [float(perf_df.loc[s, col]) for s in MODELS]
        bars = ax_a.barh(y + offset, vals, height=h * 0.88, color=clr, edgecolor="white", label=lbl)
        for b, rv in zip(bars, raw_vals):
            ax_a.text(abs(rv) + 0.014, b.get_y() + b.get_height() / 2, f"{rv:+.2f}", va="center", ha="left", fontsize=7.4, color="#222222")
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([MODEL_LABELS[s].replace("DeepSeek-V4.1-Flash", "DeepSeek\nV4.1-Flash").replace("Llama 4 Maverick", "Llama 4\nMaverick") for s in MODELS])
    ax_a.set_ylim(3.6, -1.25)
    ax_a.set_xlim(0, 0.84)
    ax_a.set_xlabel("|Spearman ρ| with Knowledge Score")
    ax_a.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(-0.01, 1.01), fontsize=7.1, columnspacing=0.8, handletextpad=0.4)
    ax_a.set_title("a   Perplexity Alignment by Task", loc="left", fontweight="bold", pad=10)
    style_ax(ax_a, "x")

    # Panel (b): Detecting low-knowledge diseases without reference labels (N=7,559)
    ax_b = fig.add_subplot(gs[0, 1])
    x_b = np.arange(len(MODELS))
    bw = 0.25
    aucs_gg, aucs_gb, aucs_ob = [], [], []
    for s in MODELS:
        df = dks_sheets[s]
        med_g = df["gene_dks"].median()
        y_low_g = (df["gene_dks"] <= med_g).astype(int) if (df["gene_dks"] < med_g).sum() == 0 else (df["gene_dks"] < med_g).astype(int)
        y_low_b = (df["dks_balanced"] < df["dks_balanced"].median()).astype(int)
        sg = df.assign(yg=y_low_g, yb=y_low_b).dropna(subset=["gene_corpus_ppl"])
        so = df.assign(yb=y_low_b).dropna(subset=["overall_corpus_ppl"])
        aucs_gg.append(roc_auc_score(sg["yg"], sg["gene_corpus_ppl"]))
        aucs_gb.append(roc_auc_score(sg["yb"], sg["gene_corpus_ppl"]))
        aucs_ob.append(roc_auc_score(so["yb"], so["overall_corpus_ppl"]))

    b1 = ax_b.bar(x_b - bw, aucs_gg, width=bw * 0.90, color="#1F4E5F", edgecolor="white", label="Gene perplexity → Low gene DKS")
    b2 = ax_b.bar(x_b, aucs_gb, width=bw * 0.90, color="#3B7A57", edgecolor="white", label="Gene perplexity → Low overall DKS")
    b3 = ax_b.bar(x_b + bw, aucs_ob, width=bw * 0.90, color="#C28538", alpha=0.82, edgecolor="white", label="Overall perplexity → Low overall DKS")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax_b.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax_b.axhline(0.5, color="#888888", linestyle="--", linewidth=0.9)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([MODEL_LABELS[s].replace("DeepSeek-V4.1-Flash", "DeepSeek\nV4.1-Flash").replace("Llama 4 Maverick", "Llama 4\nMaverick") for s in MODELS], fontsize=7.7)
    ax_b.set_ylim(0.40, 1.10)
    ax_b.set_ylabel("AUROC Across 7,559 Diseases")
    ax_b.legend(frameon=False, loc="upper right", fontsize=7.0)
    ax_b.set_title("b   Detecting Low-Knowledge Diseases", loc="left", fontweight="bold", pad=10)
    style_ax(ax_b, "y")

    # Panel (c): Balanced DKS across quartiles of gene vs overall perplexity
    ax_c = fig.add_subplot(gs[0, 2])
    q_x = np.arange(1, 5)
    for slug in MODELS:
        df_g = dks_sheets[slug].dropna(subset=["gene_corpus_ppl", "dks_balanced"]).copy()
        df_g["q"] = pd.qcut(df_g["gene_corpus_ppl"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
        g_means, g_cis = [], []
        for q in [1, 2, 3, 4]:
            vals = df_g.loc[df_g["q"] == q, "dks_balanced"].to_numpy()
            g_means.append(np.mean(vals))
            g_cis.append(1.96 * np.std(vals, ddof=1) / np.sqrt(len(vals)))
        ax_c.errorbar(q_x, g_means, yerr=g_cis, marker="o", markersize=5.0, linewidth=2.0, capsize=3.0, color=MODEL_COLORS[slug], label=MODEL_LABELS[slug])
        df_o = dks_sheets[slug].dropna(subset=["overall_corpus_ppl", "dks_balanced"]).copy()
        df_o["q"] = pd.qcut(df_o["overall_corpus_ppl"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
        o_means = [df_o.loc[df_o["q"] == q, "dks_balanced"].mean() for q in [1, 2, 3, 4]]
        ax_c.plot(q_x, o_means, linestyle="--", linewidth=1.1, alpha=0.45, color=MODEL_COLORS[slug])
    ax_c.plot([], [], linestyle="--", linewidth=1.2, color="#555555", alpha=0.7, label="Overall perplexity (dashed)")
    ax_c.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9, alpha=0.7)
    ax_c.set_xticks(q_x)
    ax_c.set_xticklabels(["Q1\n(Lowest)", "Q2", "Q3", "Q4\n(Highest)"])
    ax_c.set_ylabel("Mean Balanced DKS (±95% CI)")
    ax_c.set_ylim(-0.92, 1.05)
    ax_c.legend(frameon=False, loc="upper right", fontsize=7.0)
    ax_c.set_title("c   Knowledge Score Across Perplexity Quartiles", loc="left", fontweight="bold", pad=10)
    style_ax(ax_c, "y")

    # Panel (d): Disease-level clinical risk screening by gene perplexity quartiles (PhenopacketStore)
    ax_d = fig.add_subplot(gs[1, 0])
    auc_lines = []
    for m_key, _, m_lbl, color in MODEL_ORDER:
        sub = ps_linked[ps_linked["model"] == m_key].dropna(subset=["upstream_gene_ppl", "upstream_dks", "upstream_overall_ppl"]).copy()
        sub["q"] = pd.qcut(sub["upstream_gene_ppl"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
        means, cis = [], []
        for q in [1, 2, 3, 4]:
            v = sub.loc[sub["q"] == q, "exact_top1"].to_numpy() * 100.0
            means.append(np.mean(v))
            cis.append(1.96 * np.std(v, ddof=1) / np.sqrt(len(v)))
        y_fail = (sub["exact_top1"] == 0).astype(int)
        auc_g = roc_auc_score(y_fail, sub["upstream_gene_ppl"])
        auc_o = roc_auc_score(y_fail, sub["upstream_overall_ppl"])
        auc_d = roc_auc_score(y_fail, -sub["upstream_dks"])
        short_lbl = m_lbl.replace("DeepSeek-V4.1-Flash", "DeepSeek").replace("Llama 4 Maverick", "Llama 4")
        auc_lines.append(f"{short_lbl:<13s} {auc_g:.2f} |  {auc_o:.2f}  | {auc_d:.2f}")
        ax_d.errorbar(q_x, means, yerr=cis, marker="o", markersize=5.2, linewidth=2.0, capsize=3.0, color=color, label=f"{short_lbl} ({means[0]:.0f}%→{means[-1]:.0f}%)")

    ax_d.set_xticks(q_x)
    ax_d.set_xticklabels(["Q1\n(Lowest)", "Q2", "Q3", "Q4\n(Highest)"])
    ax_d.set_ylim(0, 98)
    ax_d.set_ylabel("PhenopacketStore Exact Top-1 (%)")
    ax_d.set_title("d   Disease-Level Clinical Screening", loc="left", fontweight="bold", pad=10)
    ax_d.legend(frameon=False, loc="upper right", fontsize=7.0)
    box_txt = "Failure AUROC (732 diseases)\nModel         gene | overall | DKS\n" + "\n".join(auc_lines)
    ax_d.text(
        0.98,
        0.53,
        box_txt,
        transform=ax_d.transAxes,
        ha="right",
        va="center",
        multialignment="left",
        fontsize=6.2,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F6F8F9", edgecolor="#CCCCCC", linewidth=0.8),
    )
    style_ax(ax_d, "y")

    # Panel (e): Perfect gene-recall diseases (gene F1 = 1.0): low vs high gene perplexity
    ax_e = fig.add_subplot(gs[1, 1])
    x_e = np.arange(len(MODEL_ORDER))
    w_e = 0.34
    lo_t1s, hi_t1s, p_vals, ns_lo, ns_hi = [], [], [], [], []
    for m_key, m_slug, _, _ in MODEL_ORDER:
        dks_m = dks_sheets[m_slug][["MONDO_id", "gene_f1", "gene_corpus_ppl", "gene_ppl_pct"]].dropna(subset=["MONDO_id"]).groupby("MONDO_id", as_index=False).first()
        sub = ps_linked[ps_linked["model"] == m_key].merge(dks_m, on="MONDO_id", how="inner")
        ceil = sub[sub["gene_f1"] >= 0.999].dropna(subset=["gene_ppl_pct"]).copy()
        g_low = ceil[ceil["gene_ppl_pct"] <= 50.0]
        g_high = ceil[ceil["gene_ppl_pct"] > 50.0]
        lo_t1s.append(float(g_low["exact_top1"].mean() * 100.0))
        hi_t1s.append(float(g_high["exact_top1"].mean() * 100.0))
        p_vals.append(stats.mannwhitneyu(g_low["exact_mrr"], g_high["exact_mrr"], alternative="two-sided").pvalue)
        ns_lo.append(len(g_low))
        ns_hi.append(len(g_high))

    ax_e.bar(x_e - w_e / 2, lo_t1s, width=w_e * 0.90, color="#1F6F78", edgecolor="white", label="Low gene perplexity (≤50th percentile)")
    ax_e.bar(x_e + w_e / 2, hi_t1s, width=w_e * 0.90, color="#C97B63", edgecolor="white", label="High gene perplexity (>50th percentile)")
    for i, (v_lo, v_hi, pv) in enumerate(zip(lo_t1s, hi_t1s, p_vals)):
        ax_e.text(i - w_e / 2, v_lo + 1.4, f"{v_lo:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#164E54")
        ax_e.text(i + w_e / 2, v_hi + 1.4, f"{v_hi:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#8F432C")
        star = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else "ns"))
        ax_e.text(i, max(v_lo, v_hi) + 7.2, f"+{v_lo - v_hi:.1f} ({star})", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#222222")

    short_models = [lbl.replace("DeepSeek-V4.1-Flash", "DeepSeek").replace("Llama 4 Maverick", "Llama 4") for _, _, lbl, _ in MODEL_ORDER]
    ax_e.set_xticks(x_e)
    ax_e.set_xticklabels([f"{lbl}\n({n1} vs {n2})" for lbl, n1, n2 in zip(short_models, ns_lo, ns_hi)], fontsize=7.5)
    ax_e.set_ylim(0, 112)
    ax_e.set_yticks([0, 20, 40, 60, 80, 100])
    ax_e.set_ylabel("PhenopacketStore Exact Top-1 (%)")
    ax_e.set_title("e   Perfect Gene Recall (F1 = 1.0): Perplexity Effect", loc="left", fontweight="bold", pad=10)
    ax_e.legend(frameon=False, loc="upper right", fontsize=7.0)
    style_ax(ax_e, "y")

    # Panel (f): Disease-level Spearman rho heatmap across PhenopacketStore vs RareBench (moved back from old 6d)
    ax_f = fig.add_subplot(gs[1, 2])
    metric_cols = [
        ("rho_mrr__dks", "Balanced\nDKS"),
        ("rho_mrr__gene_dks", "Gene\nDKS"),
        ("rho_mrr__phen_dks", "Phenotype\nDKS"),
        ("rho_mrr__gene_ppl", "Gene\nperplexity"),
        ("rho_mrr__phen_ppl", "Phenotype\nperplexity"),
        ("rho_mrr__overall_ppl", "Overall\nperplexity"),
    ]
    ps_corr = corr_df[corr_df["scope"] == "PhenopacketStore"].set_index("model")
    rb_corr = corr_df[corr_df["scope"] == "Phenotype-only (RareBench)"].set_index("model")

    mat, row_labels = [], []
    for scope_tag, cdf in [("Phenotype+Gene", ps_corr), ("Phenotype-only", rb_corr)]:
        for m_key, _, m_lbl, _ in MODEL_ORDER:
            short = m_lbl.replace("DeepSeek-V4.1-Flash", "DeepSeek").replace("Llama 4 Maverick", "Llama 4")
            row_labels.append(f"{short}")
            mat.append([float(cdf.loc[m_key, col]) for col, _ in metric_cols])
    mat = np.array(mat)

    im = ax_f.imshow(mat, cmap="RdBu_r", vmin=-0.75, vmax=0.75, aspect="auto")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            txt_col = "white" if abs(v) >= 0.42 else "#1A1A1A"
            sign = "+" if v > 0 else ""
            ax_f.text(c, r, f"{sign}{v:.2f}", ha="center", va="center", fontsize=7.1, color=txt_col, fontweight="bold" if abs(v) >= 0.40 else "normal")

    ax_f.axhline(3.5, color="white", linewidth=2.4)
    ax_f.axvline(2.5, color="white", linewidth=1.8)
    ax_f.set_xticks(np.arange(len(metric_cols)))
    ax_f.set_xticklabels([lbl for _, lbl in metric_cols], fontsize=6.6)
    ax_f.set_yticks(np.arange(len(row_labels)))
    ax_f.set_yticklabels(row_labels, fontsize=7.4)
    ax_f.text(-0.28, 1.5, "Phenotype\n+ Gene", transform=ax_f.get_yaxis_transform(), ha="right", va="center", fontsize=7.2, fontweight="bold", color="#1F4E5F", rotation=90)
    ax_f.text(-0.28, 5.5, "Phenotype\nonly", transform=ax_f.get_yaxis_transform(), ha="right", va="center", fontsize=7.2, fontweight="bold", color="#666666", rotation=90)
    ax_f.set_title("f   Upstream Metrics → Downstream MRR (Spearman ρ)", loc="left", fontweight="bold", pad=10)
    cbar = fig.colorbar(im, ax=ax_f, fraction=0.044, pad=0.03)
    cbar.set_label("Spearman ρ", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.3)

    for ext, kw in [(".png", {"dpi": 300}), (".pdf", {})]:
        fig.savefig(OUT_PREFIX.with_suffix(ext), bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print(f"Saved Fig. 4 (6-panel 2x3) -> {OUT_PREFIX}.png")


if __name__ == "__main__":
    main()
