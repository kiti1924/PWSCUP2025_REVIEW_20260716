# PWSCUP2025 Review Public Analysis

This repository contains the public analysis data and source code prepared for a research paper on PWSCUP2025.

The materials were extracted from a private working repository for reproducibility checks, review, and follow-up analysis. Local environment files, private notes, non-public source materials, and generated intermediate artifacts are not included.

## Repository Contents

| Path | Description |
| --- | --- |
| `Final_0521.csv` | Public analysis dataset. It contains aggregated data for 24 teams and 56 columns. |
| `Final_0521.json` | Metadata for `Final_0521.csv`, including column definitions, variable groups, descriptions, and data types. |
| `analysis_0529.ipynb` | Jupyter Notebook for the exploratory, statistical, and model-based analyses used for the paper. |
| `analysis_utils/` | Helper modules used by the notebook. |
| `paper/` | Camera-ready LaTeX source, referenced figures, bibliography, and compiled PDF. |
| `requirements.txt` | Main Python package requirements for reproducing the analysis. |

## Dataset Overview

`Final_0521.csv` is a public analysis dataset summarizing team-level information for PWSCUP2025. The main variable groups are:

- `meta`: team identifiers and analysis control flags such as missing or retired status
- `utility`: utility evaluation scores
- `anonymity`: anonymity scores, penalties, and final anonymity-related scores
- `attack`: attack-related scores and reconstructed attack-method variables
- `cup`: overall competition score and rank
- `A*`: features related to anonymization methods
- `M*`: features related to machine learning or model usage
- `C*`: features related to attack methods

See `Final_0521.json` for detailed column-level definitions.

## Analysis Scope

`analysis_0529.ipynb` mainly covers:

- Overview of overall score, anonymity score, utility score, and attack score
- Univariate analyses for anonymization methods, attack methods, and machine learning usage
- Statistical tests and effect-size estimates, including Welch's t-test, Welch ANOVA, Spearman correlation, Cohen's d, Hedges' g, and Cliff's delta
- Regression model search using AICc, BIC, and leave-one-out cross-validation
- Random Forest feature importance and SHAP-based interpretation support
- Exploratory analysis of interactions between anonymization methods and attack methods

Running the notebook may generate CSV files and figures under `outputs/`.

## Setup

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

Start Jupyter Notebook and run `analysis_0529.ipynb` from top to bottom.

```bash
jupyter notebook analysis_0529.ipynb
```

The notebook reads `Final_0521.csv` and `Final_0521.json` from the repository root.

```python
from analysis_utils.data_utils import read_and_prepare_csv_json

df, spec, df_A, df_M, df_C = read_and_prepare_csv_json(
    "Final_0521.csv",
    "Final_0521.json",
)
```

To independently recompute the paper's headline effect sizes, selected models,
and dyadic IRRs, run:

```bash
python validate_paper_results.py
```

The command exits with an error if a reported result no longer matches the
public data within the precision used in the paper.

To regenerate the three statistical figures included in the paper, run:

```bash
python generate_paper_figures.py
```

The figures are written to `outputs/`.

The loading helper returns the following data frames:

- `df`: original dataset
- `df_A`: records with `Missing == 0`
- `df_M`: same analysis population as `df_A`
- `df_C`: `df_A` excluding records with `Retired == 1`

## Helper Modules

The `analysis_utils/` package contains the following modules:

- `data_utils.py`: CSV/JSON loading and creation of analysis data frames
- `stats_utils.py`: mean differences, Welch tests, effect sizes, correlations, ANOVA, and pairwise association utilities
- `model_utils.py`: OLS helpers, AICc, LOOCV, and model search with interaction terms
- `workflow_utils.py`: notebook-level workflows for univariate and regression analyses
- `plot_utils.py`: Random Forest feature importance and SHAP visualizations

## Notes

- This repository contains only the analysis data and code that can be made public.
- Notebook output cells may include environment-dependent displays or previous execution logs. For reproducibility checks, rerun the notebook in a local environment.
- `outputs/` is used as the output directory for generated analysis results.
- License and citation information should be added according to the publication policy for the paper.
