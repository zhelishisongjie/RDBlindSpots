<h1 align="center">RDBlindSpots</h1>

<p align="center">
  <strong>Shared blind spots and gene perplexity predict<br>rare-disease diagnostic failures in large language models</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2f855a.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Knowledge%20Audit-7%2C559%20unique%20MONDO%20diseases-1769aa.svg" alt="7,559 unique active MONDO diseases">
  <img src="https://img.shields.io/badge/Clinical%20Validation-4%2C891%20cases-0f766e.svg" alt="4,891 clinical cases">
  <img src="https://img.shields.io/badge/Models-4%20LLMs-4f46e5.svg" alt="4 LLMs">
</p>

<p align="center">
  <a href="#overview">&#129516; Overview</a> &nbsp;&middot;&nbsp;
  <a href="#datasets--mapping-tables">&#128451;&#65039; Datasets</a> &nbsp;&middot;&nbsp;
  <a href="#quick-start">&#128640; Quick Start</a> &nbsp;&middot;&nbsp;
  <a href="#reproduction">&#128300; Reproduction</a> &nbsp;&middot;&nbsp;
  <a href="#citation">&#128214; Citation</a>
</p>

---

## Overview

**RDBlindSpots** provides the official code, standardized benchmarks, ontology mapping tables, and processed evaluation datasets for:

> **Shared blind spots and gene perplexity predict rare-disease diagnostic failures in large language models**

Existing rare-disease diagnostic benchmarks evaluate only a narrow subset of more than 7,500 cataloged rare disorders, concealing structural knowledge deficits that lead to severe diagnostic failure in clinical settings. In this study, we audit structured phenotype–gene knowledge across **7,559 unique active MONDO rare diseases** (6,629 OMIM and 930 Orphanet entries; deduplicated from 9,172 HPO-annotated entries) in four large language models (**Qwen4-max**, **KIMI-k3.1-pro**, **DeepSeek-V4.1-Flash**, and **Llama 4 Maverick**) and link upstream knowledge and token perplexity to downstream clinical diagnostic accuracy across **4,891 cases** from four external cohorts (**FGDD**, **MyGene2**, **PhenopacketStore**, and **RareBench**).

<div align="center">
  <img src="./figures/fig1_knowledge_and_blindspots.png" alt="Structured rare-disease knowledge and shared blind spots across 7,559 unique active MONDO diseases" width="100%">
  <br>
  <sub><strong>Figure 1. Structured rare-disease knowledge and shared blind spots across 7,559 unique active MONDO diseases.</strong> All four LLMs show stronger mastery of causal genes than comprehensive phenotype profiles and share 1,710 cross-model blind-spot disorders (22.6%; 4/4 gene F1 = 0).</sub>
</div>

<br>

| **Shared Blind Spots** | **Benchmark Optimism Bias** | **Gene Perplexity & Pre-Inference Risk** |
| :---: | :---: | :---: |
| **22.6%** of rare diseases (**1,710 / 7,559**) show complete causal-gene recall failure (gene F1 = 0) simultaneously across all four LLM families. | Legacy benchmarks contain only **0.7%–4.2%** shared blind spots versus **45.0%** in PhenopacketStore. | Closed-set **gene perplexity** detects downstream clinical top-1 failure without reference labels (**AUROC up to 0.818**). |
| Driven by recent discovery, sparse PubMed literature, subtype numbering, and specialty disparities (**full-catalog AUROC = 0.894; AUPRC = 0.755**). | Across all four cohorts, shared blind spots suffer an **89.0%–96.5%** exact top-1 diagnostic failure rate (MONDO-clustered bootstrap *P* < 10⁻²³). | Gene-anchored pre-inference risk stratification predicts top-10 failure without external databases (**AUROC 0.790–0.825** across 3,769 cases). In **16,000 real multi-gene calls (6–11 genes)**, **mean gene perplexity** serves as a general-purpose default that stays robust under bystander hijacking and improves post-inference HPO/OMIM consistency guardrails across all 16 model-by-arm settings. |

---

## What's Included

| Resource | Location | Contents |
| --- | --- | --- |
| **Knowledge & clinical benchmarks** | `data/benchmarks/` | 7,559 unique active MONDO probing benchmark (`benchmark_dedup_audit_7559.xlsx` audit included), 4 cleaned external clinical diagnostic cohorts (4,891 cases), cleaning audit report, and 7,559-disease external metadata table. |
| **Processed evaluation metrics** | `data/summary_metrics/` | Complete disease-level DKS/perplexity tables, cross-model consensus matrices, 5-fold out-of-fold external attribution results, downstream clinical linkage workbooks, and real 16,000-call multi-gene inference outputs (enables zero-API-cost reproduction of all analyses and figures). |
| **Ontology standardization tables** | `data/mapping_tables/` | Complete standardized lookup tables for predicted genes (HGNC / NCBI Gene, 14,605 unique strings; 100.0% 500-prediction binary audit), phenotypes (HPO via full OntologyAligner, 44,765 unique strings; 99.8% binary audit), and clinical diagnoses (MONDO via full OntologyAligner, 48,718 unique strings; 95.2% binary audit). |
| **Analysis & figure scripts** | `code/` | End-to-end scripts for benchmark deduplication, structured knowledge probing, untruncated content-token perplexity computation, ontology standardization, DKS/consensus scoring, external attribution, clinical diagnosis linkage, gene-anchored risk stratification + real multi-gene inference, and publication figure generation. |
| **Publication figures** | `figures/` | High-resolution PNG previews for Main Figures 1–5 and Supplementary Figures 1–4. |

<details>
<summary><strong>Repository structure</strong></summary>

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── configs/
│   ├── LLM_config.example.json
│   └── standardization_api_config.example.json
├── code/
│   ├── metrics_utils.py
│   ├── stats_utils.py
│   ├── knowledge_probing/
│   │   ├── clean_benchmark_to_unique_mondo.py
│   │   ├── knowledge_runner.py
│   │   ├── run_qwen4_max.py
│   │   ├── run_kimi_k3_1_pro.py
│   │   ├── run_deepseek_v4_flash.py
│   │   ├── run_llama4_maverick.py
│   │   ├── compute_ppl_from_jsonl.py
│   │   ├── standardize_genes_ncbi.py
│   │   ├── standardize_phenotypes_full_oa.py
│   │   └── analyze_dks_and_states.py
│   ├── disease_features/
│   │   ├── build_disease_meta_features.py
│   │   └── run_disease_attribution_analysis.py
│   ├── diagnosis/
│   │   ├── clean_diagnosis_questions.py
│   │   ├── diagnosis_runner.py
│   │   ├── run_diagnosis_qwen4_max.py
│   │   ├── run_diagnosis_kimi_k3_1_pro.py
│   │   ├── run_diagnosis_deepseek_v4_flash.py
│   │   ├── run_diagnosis_llama4_maverick.py
│   │   ├── standardize_diagnosis_mondo_full_oa.py
│   │   ├── analyze_diagnosis_and_knowledge_linkage.py
│   │   ├── run_live_reverse_probing.py
│   │   ├── analyze_inference_time_triage.py
│   │   ├── build_multigene_benchmark.py
│   │   ├── run_multigene_inference.py
│   │   └── standardize_and_eval_multigene.py
│   └── figures/
│       ├── fig1_knowledge_and_blindspots.py
│       ├── fig2_disease_characteristics.py
│       ├── fig3_clinical_diagnosis_and_collapse.py
│       ├── fig4_perplexity_and_disease_screening.py
│       ├── fig5_patient_risk_stratification.py
│       ├── supp_fig1_output_volume_and_metadata.py
│       ├── supp_fig2_hierarchy_mrr_and_rarebench.py
│       ├── supp_fig3_gene_perplexity_decile_recall.py
│       └── supp_fig4_patient_risk_sensitivity.py
├── data/
│   ├── benchmarks/
│   │   ├── disease_to_phenotype_to_gene_with_questions.xlsx
│   │   ├── benchmark_dedup_audit_7559.xlsx
│   │   ├── disease_meta_features.csv
│   │   ├── FGDD_questions.xlsx
│   │   ├── SHEPHERD_MyGene2_questions.xlsx
│   │   ├── PhenopacketStore_questions.xlsx
│   │   ├── RareBench_questions.xlsx
│   │   └── cleaning_audit_report.xlsx
│   ├── summary_metrics/
│   │   ├── all_models_performance_metrics.xlsx
│   │   ├── all_models_dks_and_states.xlsx
│   │   ├── cross_model_comparison.xlsx
│   │   ├── disease_feature_attribution.xlsx
│   │   ├── downstream_diagnosis_analysis.xlsx
│   │   ├── inference_time_triage_analysis.xlsx
│   │   └── multigene_real_inference_analysis.xlsx
│   └── mapping_tables/
│       ├── Table_Mapping_1_Gene.xlsx
│       ├── Table_Mapping_2_Phenotype.xlsx
│       ├── Table_Mapping_3_Disease.xlsx
│       └── Mapping_Summary_Overview.xlsx
└── figures/
    ├── fig1_knowledge_and_blindspots.png
    ├── fig2_disease_characteristics.png
    ├── fig3_clinical_diagnosis_and_collapse.png
    ├── fig4_perplexity_and_disease_screening.png
    ├── fig5_patient_risk_stratification.png
    ├── supp_fig1_output_volume_and_metadata.png
    ├── supp_fig2_hierarchy_mrr_and_rarebench.png
    ├── supp_fig3_gene_perplexity_decile_recall.png
    └── supp_fig4_patient_risk_sensitivity.png
```

</details>

---

## Datasets & Mapping Tables

### 1. Upstream Knowledge Benchmark & Clinical Evaluation Cohorts

| Dataset | File | Modality | Evaluated Size | Source / Attribution |
| --- | --- | --- | ---: | --- |
| **HPO Rare-Disease Benchmark** | `data/benchmarks/disease_to_phenotype_to_gene_with_questions.xlsx` | Structured phenotype & causal gene probing | 7,559 unique MONDO diseases | Human Phenotype Ontology (HPO), OMIM (6,629), Orphanet (930) |
| **FGDD** | `data/benchmarks/FGDD_questions.xlsx` | Phenotype + variant gene | 642 cases (200 MONDO) | Facial Phenotype–Gene–Disease Dataset |
| **MyGene2** | `data/benchmarks/SHEPHERD_MyGene2_questions.xlsx` | Phenotype + variant gene | 145 cases (43 MONDO) | MyGene2 / SHEPHERD public benchmark |
| **PhenopacketStore** | `data/benchmarks/PhenopacketStore_questions.xlsx` | Phenotype + variant gene | 2,982 cases (771 MONDO) | GA4GH PhenopacketStore (capped at 5 cases/disease) |
| **RareBench** | `data/benchmarks/RareBench_questions.xlsx` | Phenotype-only (RAMEDIS, LIRICAL, HMS, MME) | 1,122 cases (383 MONDO) | RareBench public benchmark |
| **Disease Metadata** | `data/benchmarks/disease_meta_features.csv` | External bibliometric & ontology features | 7,559 unique MONDO diseases | PubMed, NCBI MedGen/Gene, HPO, MONDO, Orphanet |

> External clinical cohorts are compiled from publicly available, de-identified datasets under their respective original releases and citations. Please cite the original cohort publications alongside this work when reusing these evaluation files.

### 2. Standardized Ontology Mapping Tables

| Mapping Table | File | Target Ontology | Unique Strings | Total Mentions | 500-Prediction Blinded Audit |
| --- | --- | --- | ---: | ---: | --- |
| **Gene mapping** | `data/mapping_tables/Table_Mapping_1_Gene.xlsx` | HGNC / NCBI Gene | 14,605 | 103,497 | 100.0% (500/500) |
| **Phenotype mapping** | `data/mapping_tables/Table_Mapping_2_Phenotype.xlsx` | Human Phenotype Ontology (HPO) | 44,765 | 376,919 | 99.8% (499/500) |
| **Disease mapping** | `data/mapping_tables/Table_Mapping_3_Disease.xlsx` | MONDO Disease Ontology | 48,718 | 195,640 | 95.2% (476/500) |

Non-exact phenotype and disease mentions were standardized using the full **OntologyAligner** three-stage pipeline (Top-5 Ontology-Aligned Retrieval, LLM Candidate Reranking, selective Hierarchy-Guided Refinement, and explicit `No Match` abstention). See our companion repository [OntologyAligner](https://github.com/zhelishisongjie/OntologyAligner) for trained OAR projection weights and vector-index construction utilities.

---

## Quick Start

### 1. Clone and create environment

```bash
git clone https://github.com/zhelishisongjie/RDBlindSpots.git
cd RDBlindSpots
conda create -n rdblindspots python=3.10
conda activate rdblindspots
python -m pip install -r requirements.txt
```

### 2. Configure API credentials (only required for re-running LLM inference or OntologyAligner APIs)

Reproducing all main figures and attribution analyses from `data/summary_metrics/` and `data/benchmarks/` requires **no API keys**. If you wish to re-run LLM probing, clinical diagnosis, or OntologyAligner standardization from scratch:

```bash
cp configs/LLM_config.example.json code/LLM_config.json
cp configs/standardization_api_config.example.json code/standardlization_api_config.json
```

Fill in your model endpoints and API keys locally. Real configuration files are ignored via `.gitignore`.

---

## Reproduction

### 1. Reproduce all main figures (zero API cost)

Using the included processed evaluation workbooks in `data/summary_metrics/` and `data/benchmarks/`:

```bash
python code/figures/fig1_knowledge_and_blindspots.py
python code/figures/fig2_disease_characteristics.py
python code/figures/fig3_clinical_diagnosis_and_collapse.py
python code/figures/fig4_perplexity_and_disease_screening.py
python code/figures/fig5_patient_risk_stratification.py
python code/figures/supp_fig1_output_volume_and_metadata.py
python code/figures/supp_fig2_hierarchy_mrr_and_rarebench.py
python code/figures/supp_fig3_gene_perplexity_decile_recall.py
python code/figures/supp_fig4_patient_risk_sensitivity.py
```

Generated 300-DPI `.png` and vector `.pdf` figures are saved to `figures/`.

### 2. Reproduce external disease attribution analysis (zero API cost)

```bash
python code/disease_features/run_disease_attribution_analysis.py
```

### 3. Full end-to-end pipeline (optional; requires LLM API access & local HPO/MONDO releases)

1. **Upstream knowledge probing & content-token perplexity** (`code/knowledge_probing/`):
   - Run `run_qwen4_max.py`, `run_kimi_k3_1_pro.py`, `run_deepseek_v4_flash.py`, and `run_llama4_maverick.py` (`temperature=0.6`, hidden reasoning disabled, untruncated token log-probabilities).
   - Extract content-token perplexity (`compute_ppl_from_jsonl.py`), standardize genes (`standardize_genes_ncbi.py`) and phenotypes (`standardize_phenotypes_full_oa.py`), and compute DKS & cross-model consensus (`analyze_dks_and_states.py`).
2. **External metadata construction & attribution** (`code/disease_features/`):
   - Build disease metadata (`build_disease_meta_features.py`) and run 5-fold cross-validated attribution (`run_disease_attribution_analysis.py`).
3. **Downstream clinical diagnosis & risk stratification** (`code/diagnosis/`):
   - Clean clinical benchmarks (`clean_diagnosis_questions.py`), run diagnostic inference (`run_diagnosis_*.py`), standardize predictions to MONDO (`standardize_diagnosis_mondo_full_oa.py`), link upstream knowledge/perplexity to clinical outcomes (`analyze_diagnosis_and_knowledge_linkage.py`), run live reverse probing (`run_live_reverse_probing.py`), and compute patient-level three-tier risk stratification (`analyze_inference_time_triage.py`).

---

## Clinical Use Notice

This repository is intended strictly for biomedical research and model safety evaluation. None of the scripts, prompts, or uncertainty signals provided here constitute a medical device or standalone clinical diagnostic tool. Any clinical integration of large language models requires prospective validation, clinician oversight, and adherence to local regulatory and patient-privacy frameworks.

---

## License

This repository is released under the MIT License. See [LICENSE](LICENSE) for details.

---

## Citation

The manuscript is currently under review. Citation details will be updated upon publication.
