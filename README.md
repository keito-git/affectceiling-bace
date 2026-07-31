# BACE: Bias-corrected Affective Ceiling Estimation

Reference implementation for estimating an information-theoretic **predictability
ceiling** of text emotion recognition from human label variation, decomposing
classifier error into irreducible (aleatoric) and reducible (epistemic)
components, and reporting only claims that pass a fixed discipline (a *claim
gate*). The framework has three layers — **Estimate**, **Separate**,
**Discipline** — followed by a cross-task application.

The ceiling is the **exact Bayes error** of the human-consensus distribution,
estimated with an anchored Dirichlet-mixture empirical Bayes estimator that is
bracketed between the plug-in (lower) and NSB (upper) estimators. Error is
decomposed with an annotator A/B split and an annotation-noise deconvolution.

## Requirements

- Python 3.10+
- Install dependencies:

```bash
pip install -r requirements.txt
```

## Repository structure

```
python/        # all source code and experiment scripts
data/          # datasets (NOT included; see "Data" below)
results/       # generated CSV/JSON outputs (created by the scripts)
figures/       # generated figures (created by make_figures.py)
```

All scripts assume this layout: they read from `../data` and write to
`../results` relative to `python/`.

## Data

Datasets are **not** distributed with this repository. Obtain them from their
original sources under their respective licenses and place them under `data/`:

| Dataset       | Task                        | License / access        |
|---------------|-----------------------------|-------------------------|
| GoEmotions    | 27 emotions + neutral       | Apache-2.0              |
| MD-Agreement  | offensiveness (binary)      | non-commercial          |
| EPIC          | irony (binary)              | non-commercial          |
| BRIGHTER      | multilingual emotion        | research use only       |

Expected layout:

```
data/
  goemotions_1.csv  goemotions_2.csv  goemotions_3.csv   # raw GoEmotions annotations
  ext/
    goemotions_splits/   md_agreement/   epic/   brighter/
```

`audit_goemotions.py` and `audit_ext.py` sanity-check the presence and schema of
these files.

## Reproducing the analysis

Run from inside `python/`. A typical order:

```bash
cd python

# 1. Estimate: freeze the annotator A/B split and the consensus/ceiling
python build_ab_split.py
python run_e1_ceiling.py          # first-pass ceiling on GoEmotions
python run_e1prime.py             # integrated (bracketed) ceiling

# 2. Separate: classifier predictions and aleatoric/epistemic decomposition
python gen_model_predictions.py        # fine-tuned transformer classifiers
python gen_ext_sota_predictions.py     # off-the-shelf classifiers for other tasks
python run_e2_decomp.py                # decomposition and reach ratio R(P)
python run_e2_multimodel.py            # reach ratio across multiple classifiers

# 3. Cross-task application
python run_ext_ceiling.py              # per-task ceilings
python run_e_crosstask_decomp.py       # cross-task decomposition

# Robustness / appendix experiments
python exp_a2_estimator_comparison.py
python exp_a3_deconv_realn.py
python exp_a4_uncertainty_sensitivity.py
python exp_ci_coverage.py

# Figures (reads results/*.csv, writes figures/*.pdf and *.png)
python make_figures.py
python make_fig6_ext.py
```

Each script has a module docstring describing its inputs, outputs, and method.
All reported numbers are read from `results/*.csv`; nothing is hard-coded.

### Few-shot LLM predictions (optional)

`gen_llm_predictions.py` queries an OpenRouter-hosted model. Provide the key via
an environment variable (it is never written to disk or logged):

```bash
export OPENROUTER_API_KEY="your-key-here"
python gen_llm_predictions.py openai/gpt-4o-mini gpt4omini_fewshot 12
```

## Tests

Self-contained correctness checks on synthetic data (no dataset or network
needed):

```bash
cd python
python test_estimators.py    # entropy-estimator bias/variance and Fano/Bayes closed forms
python test_v2.py            # deconvolution recovery and mixture empirical Bayes
```

## License

Released under the MIT License (see `LICENSE`).
