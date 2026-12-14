"""Figure 2: Intrinsic disease characteristics driving systemic cross-model knowledge blind spots (N=7,559)."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
SUMMARY_DIR = REPO_ROOT / "data" / "summary_metrics"
OUT_DIR = REPO_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PREFIX = OUT_DIR / "fig2_disease_characteristics"

FEAT_PRETTY = {
    "log_disease_pubmed": "Disease PubMed Count (log)",
    "hpo_first_curation_year": "HPO First Curation Year",
    "disease_first_pub_year": "First Publication Year",
    "log_subtype_number": "Subtype Number (log)",
    "mean_hpo_depth": "Mean HPO Term Depth",
    "name_word_count": "Disease Name Word Count",
    "mean_hpo_ic": "Mean HPO Information Content",
    "log_gene_pubmed": "Causal Gene PubMed (log)",
    "log_gold_phenotypes": "Gold HPO Phenotype Count (log)",
    "log_mondo_synonyms": "MONDO Synonym Count (log)",
    "n_organ_systems": "Organ Systems Involved",
    "log_disease_pubmed_5y": "Recent 5-yr PubMed (log)",
    "is_numbered_subtype": "Is Numbered Subtype",
    "is_omim": "OMIM vs Orphanet Registry",
    "log_gold_genes": "Causal Gene Count (log)",
    "log_hpo_curated_pmids": "HPO Curated PMIDs (log)",
}

ORGAN_SHORT = {
    "Abnormality of the immune system": "Immune system",
    "Abnormality of head or neck": "Head or neck",
    "Abnormality of the nervous system": "Nervous system",
    "Neoplasm": "Neoplasm",
    "Abnormality of the genitourinary system": "Genitourinary",
    "Abnormality of the cardiovascular system": "Cardiovascular",
    "Abnormality of the ear": "Ear",
    "Abnormality of the musculoskeletal system": "Musculoskeletal",
    "Abnormality of the integument": "Integument / Skin",
    "Abnormality of the endocrine system": "Endocrine system",
    "Abnormality of the eye": "Eye / Ophthalmology",
    "Abnormality of the digestive system": "Digestive system",
    "Abnormality of metabolism/homeostasis": "Metabolism / Homeostasis",
    "Abnormality of blood and blood-forming tissues": "Blood / Hematology",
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
        "axes.titlesize": 10.8,
        "axes.labelsize": 9.3,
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


def main():
    attr_path = SUMMARY_DIR / "disease_feature_attribution.xlsx"
    cross_path = SUMMARY_DIR / "cross_model_comparison.xlsx"
    cv_df = pd.read_excel(attr_path, sheet_name="cv_model_performance").set_index("target")
    cls_df = pd.read_excel(attr_path, sheet_name="blindspot_cls_performance")
    cons_df = pd.read_excel(cross_path, sheet_name="consensus_counts").set_index("n_models_matching")
    mv_df = pd.read_excel(attr_path, sheet_name="multivar_importance_beta")
    era_df = pd.read_excel(attr_path, sheet_name="subgroup_discovery_era")
    pub_df = pd.read_excel(attr_path, sheet_name="subgroup_pubmed_volume")
    sub_df = pd.read_excel(attr_path, sheet_name="subgroup_numbered_subtype")
    sys_df = pd.read_excel(attr_path, sheet_name="subgroup_organ_system")
    or_df = pd.read_excel(attr_path, sheet_name="or_4of4_gene_zero_1vsrest")

    cv_r2 = float(cv_df.loc["4-Model Mean Pooled DKS", "cv5_r2"])
    cv_rho = float(cv_df.loc["4-Model Mean Pooled DKS", "cv5_spearman_rho"])
    n_gz4 = int(cons_df.loc[4, "Gene_F1_Zero_diseases"])
    n_rest = int(cons_df["Gene_F1_Zero_diseases"].sum()) - n_gz4
    pri_cls = cls_df[cls_df["task"].str.startswith("Primary:") & cls_df["model"].str.startswith("HistGradientBoosting")].iloc[0]
    cv_auroc_1vr = float(pri_cls["cv5_auroc"])
    cv_auprc_1vr = float(pri_cls["cv5_auprc"])

    fig, axes = plt.subplots(2, 3, figsize=(19.8, 10.6), dpi=300)
    plt.subplots_adjust(hspace=0.38, wspace=0.52)

    # Panel (a): Top 10 Multivariable Drivers of 4-Model Mean Pooled DKS
    ax_a = axes[0, 0]
    top_mv = mv_df[mv_df["target"] == "4-Model Mean Pooled DKS"].sort_values("hgb_perm_importance_r2", ascending=False).head(10)
    y_a = np.arange(len(top_mv))
    colors_a = ["#1F6F78" if b >= 0 else "#A64B4B" for b in top_mv["ridge_std_beta"]]
    ax_a.barh(y_a, top_mv["hgb_perm_importance_r2"], height=0.62, color=colors_a, edgecolor="white")
    for i, r in enumerate(top_mv.itertuples()):
        sign = "+" if r.ridge_std_beta >= 0 else "−"
        ax_a.text(r.hgb_perm_importance_r2 + 0.003, i, f"{r.hgb_perm_importance_r2:.3f} ({sign})", va="center", ha="left", fontsize=7.8)
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([FEAT_PRETTY.get(f, f) for f in top_mv["feature"]], fontsize=8.2)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 0.185)
    ax_a.set_xlabel("Permutation Importance (ΔR²)")
    ax_a.text(
        0.97,
        0.06,
        f"5-fold CV R² = {cv_r2:.3f}\nSpearman ρ = {cv_rho:.3f}\nFull-catalog AUROC = {cv_auroc_1vr:.3f}\nFull-catalog AUPRC = {cv_auprc_1vr:.3f}",
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F6F7", edgecolor="#CCCCCC"),
    )
    ax_a.set_title("a   Top Intrinsic Predictors of 4-Model Knowledge", loc="left", fontweight="bold", pad=10)
    style_ax(ax_a, "x")

    # Panel (b): Discovery Era Cliff
    ax_b = axes[0, 1]
    era_plot = era_df[era_df["subgroup"] != "Unknown"].reset_index(drop=True)
    x_b = np.arange(len(era_plot))
    bars_b = ax_b.bar(x_b, era_plot["pct_4of4_gene_zero"], width=0.58, color="#C45B4D", alpha=0.85, edgecolor="white")
    for idx_b, (b, v) in enumerate(zip(bars_b, era_plot["pct_4of4_gene_zero"])):
        if idx_b == 3:
            ax_b.text(b.get_x() + b.get_width() / 2, v - 2.4, f"{v:.1f}%", ha="center", va="top", fontsize=8.1, fontweight="bold", color="white")
        else:
            ax_b.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#7A251B")
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([f"{r.subgroup}\n(n={r.n_diseases})" for r in era_plot.itertuples()], fontsize=7.8)
    ax_b.set_ylim(0, 95)
    ax_b.set_ylabel("4/4 Gene F1 = 0 Blind Spot (%)", color="#7A251B")
    style_ax(ax_b, "y")

    ax_b2 = ax_b.twinx()
    ax_b2.plot(x_b, era_plot["mean_dks_pooled"], color="#1F4E5F", marker="o", linewidth=2.2, markersize=6)
    ax_b2.axhline(0, color="#666666", linestyle=":", linewidth=0.8)
    ax_b2.set_ylabel("Mean Pooled DKS", color="#1F4E5F")
    ax_b2.set_ylim(-0.95, 0.85)
    ax_b2.spines["top"].set_visible(False)
    era_2020_pct = float(era_plot.iloc[-1]["pct_4of4_gene_zero"])
    ax_b.set_title(f"b   Discovery Era Cliff (2020–2026 = {era_2020_pct:.1f}% Blind Spot)", loc="left", fontweight="bold", pad=10)

    # Panel (c): Linked PubMed Volume Threshold (exclude 285 unlinked entries matching Panel b)
    ax_c = axes[0, 2]
    pub_plot = pub_df[pub_df["subgroup"].astype(str) != "0"].reset_index(drop=True)
    x_c = np.arange(len(pub_plot))
    bars_c = ax_c.bar(x_c, pub_plot["pct_4of4_gene_zero"], width=0.58, color="#546A7B", alpha=0.85, edgecolor="white")
    for b, v in zip(bars_c, pub_plot["pct_4of4_gene_zero"]):
        ax_c.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#2B3D4B")
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([f"{r.subgroup}\n(n={r.n_diseases})" for r in pub_plot.itertuples()], fontsize=7.8)
    ax_c.set_ylim(0, 52)
    ax_c.set_ylabel("4/4 Gene F1 = 0 Blind Spot (%)", color="#2B3D4B")
    style_ax(ax_c, "y")

    ax_c2 = ax_c.twinx()
    ax_c2.plot(x_c, pub_plot["mean_dks_pooled"], color="#1F6F78", marker="s", linewidth=2.2, markersize=5.8)
    ax_c2.axhline(0, color="#666666", linestyle=":", linewidth=0.8)
    ax_c2.set_ylabel("Mean Pooled DKS", color="#1F6F78")
    ax_c2.set_ylim(-0.65, 0.70)
    ax_c2.spines["top"].set_visible(False)
    ax_c.set_title("c   Linked PubMed Volume (<10 Papers Cliff)", loc="left", fontweight="bold", pad=10)

    # Panel (d): Numbered Subtype Cliff (4/4 Gene F1 = 0 % + Mean Pooled DKS)
    ax_d = axes[1, 0]
    x_d = np.arange(len(sub_df))
    bars_d = ax_d.bar(x_d, sub_df["pct_4of4_gene_zero"], width=0.58, color="#C28538", alpha=0.88, edgecolor="white")
    for idx_b, (b, v) in enumerate(zip(bars_d, sub_df["pct_4of4_gene_zero"])):
        if idx_b == 2:
            ax_d.text(b.get_x() + b.get_width() / 2, v - 2.2, f"{v:.1f}%", ha="center", va="top", fontsize=8.1, fontweight="bold", color="white")
        else:
            ax_d.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#7A4E16")
    sub_short = ["Non-num.", "Sub 1–3", "Sub 4–10", "Sub 11–30", "Sub >30"]
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([f"{lbl}\n({int(n):,})" for lbl, n in zip(sub_short, sub_df["n_diseases"])], fontsize=7.9)
    ax_d.set_ylim(0, 68)
    ax_d.set_ylabel("4/4 Gene F1 = 0 Blind Spot (%)", color="#7A4E16")
    style_ax(ax_d, "y")

    ax_d2 = ax_d.twinx()
    ax_d2.plot(x_d, sub_df["mean_dks_pooled"], color="#1F4E5F", marker="D", linewidth=2.1, markersize=5.5)
    ax_d2.axhline(0, color="#666666", linestyle=":", linewidth=0.8)
    ax_d2.set_ylabel("Mean Pooled DKS", color="#1F4E5F")
    ax_d2.set_ylim(-0.65, 0.55)
    ax_d2.spines["top"].set_visible(False)
    sub_gt30_pct = float(sub_df.iloc[-1]["pct_4of4_gene_zero"])
    ax_d.set_title(f"d   Numbered Subtype Cliff (>30 = {sub_gt30_pct:.1f}% Blind Spot)", loc="left", fontweight="bold", pad=10)

    # Panel (e): Clinical Specialty (Primary Organ System) Lollipop
    ax_e = axes[1, 1]
    sys_sorted = sys_df.sort_values("mean_dks_pooled", ascending=True).reset_index(drop=True)
    y_e = np.arange(len(sys_sorted))
    vals_e = sys_sorted["mean_dks_pooled"].to_numpy()
    cols_e = ["#A64B4B" if v < 0 else "#1F6F78" for v in vals_e]
    ax_e.hlines(y_e, 0, vals_e, color=cols_e, linewidth=2.2, alpha=0.85)
    ax_e.scatter(vals_e, y_e, color=cols_e, s=46, zorder=4)
    ax_e.axvline(0, color="#444444", linewidth=0.9)
    for i, r in enumerate(sys_sorted.itertuples()):
        ha = "right" if r.mean_dks_pooled < 0 else "left"
        dx = -0.025 if r.mean_dks_pooled < 0 else 0.025
        ax_e.text(r.mean_dks_pooled + dx, i, f"{r.pct_4of4_gene_zero:.0f}%", va="center", ha=ha, fontsize=7.5, color="#333333")
    ax_e.set_yticks(y_e)
    ax_e.set_yticklabels([f"{ORGAN_SHORT.get(s, s)} ({n})" for s, n in zip(sys_sorted["subgroup"], sys_sorted["n_diseases"])], fontsize=7.9)
    ax_e.set_xlim(-0.56, 0.48)
    ax_e.set_xlabel("Mean Pooled DKS  (labels = % 4/4 Gene F1 = 0)")
    ax_e.set_title("e   Specialty Disparities Across Organ Systems", loc="left", fontweight="bold", pad=10)
    style_ax(ax_e, "x")

    # Panel (f): Multivariable Odds Ratios Predicting 4/4 Gene F1 = 0 Across Full Catalog (N=7,559)
    ax_f = axes[1, 2]
    or_top = or_df.reindex(or_df["log_odds_per_SD"].abs().sort_values(ascending=False).index).head(10)
    or_top = or_top.sort_values("odds_ratio_per_SD", ascending=True).reset_index(drop=True)
    y_f = np.arange(len(or_top))
    ors = or_top["odds_ratio_per_SD"].to_numpy()
    cols_f = ["#A64B4B" if v >= 1.0 else "#1F6F78" for v in ors]
    ax_f.hlines(y_f, 1.0, ors, color=cols_f, linewidth=2.3, alpha=0.85)
    ax_f.scatter(ors, y_f, color=cols_f, s=55, zorder=4)
    ax_f.axvline(1.0, color="#333333", linestyle="--", linewidth=1.0)
    for i, v in enumerate(ors):
        if v >= 1.0:
            ax_f.text(v * 1.12, i, f"OR={v:.2f}", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#7A251B")
        else:
            ax_f.text(v * 0.89, i, f"OR={v:.2f}", va="center", ha="right", fontsize=7.8, fontweight="bold", color="#164E54")
    ax_f.set_xscale("log")
    ax_f.set_xlim(0.22, 10.0)
    ax_f.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    ax_f.set_xticklabels(["0.25", "0.5", "1.0", "2.0", "4.0", "8.0"])
    ax_f.set_yticks(y_f)
    ax_f.set_yticklabels([FEAT_PRETTY.get(f, f) for f in or_top["feature"]], fontsize=8.0)
    ax_f.set_xlabel("Odds Ratio per 1 SD (← Non-Blind-Spot  |  4/4 Gene F1 = 0 →)")
    ax_f.text(
        0.97,
        0.06,
        f"Full catalog (N=7,559)\nBlind spots (n={n_gz4:,}) vs others (n={n_rest:,})\nAUROC = {cv_auroc_1vr:.3f} | AUPRC = {cv_auprc_1vr:.3f}",
        transform=ax_f.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F6F7", edgecolor="#CCCCCC"),
    )
    ax_f.set_title("f   Multivariable Odds Ratios for 4/4 Shared Blind Spots", loc="left", fontweight="bold", pad=10)
    style_ax(ax_f, "x")

    for ext, kw in [(".png", {"dpi": 300}), (".pdf", {}), (".tif", {"dpi": 300})]:
        out = OUT_PREFIX.with_suffix(ext)
        fig.savefig(out, bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print(f"Saved Figure 2 -> {OUT_PREFIX}.png / .pdf / .tif")


if __name__ == "__main__":
    main()
