# NYC Electricity Demand Forecasting

Forecasts the hourly electricity demand of New York City (NYISO Zone J) 24 hours ahead, using past demand (EIA), weather (Open-Meteo) and calendar features.

## Results

Test set, January 2025 to November 2026:

| Model | MAE (MWh) | MAPE (%) |
|---|---|---|
| Same hour last week (baseline) | 532 | 8.73 |
| Same hour yesterday (baseline) | 369 | 6.15 |
| Linear regression / Ridge | 306 | 5.09 |
| Random Forest | 267 | 4.37 |
| LightGBM (final model, chosen on validation) | 274 | 4.44 |

## Setup

```bash
pip install -r requirements.txt   # Python 3.12
```

The data is included in the repo. Only notebook 01 needs an EIA API key: copy `.env.example` to `.env` and set `EIA_API_KEY` ([free registration](https://www.eia.gov/opendata/register.php)).

## Notebooks

Run them from the project root, in order:

| Notebook | Purpose |
|---|---|
| `01_data_preparation` | Download and clean the data, build the features, split by time |
| `02_eda` | Explore the training set |
| `03_ridge_regression` | Ridge tuning, compared with the naive baselines |
| `04_linear_regression` | Linear regression |
| `05_random_forest` | Random Forest tuning |
| `06_lightgbm` | LightGBM tuning |
| `07_test_evaluation` | Test scores, error analysis, ablation and SHAP |

## Folders

- `data/`: raw downloads and processed datasets
- `utils/`: shared code for loading data, the naive baselines, metrics and plots
- `params/`: selected hyperparameters of each model
- `results/`: metrics and predictions
- `report/`: LaTeX report

## Report

The compiled report is [`report/main.pdf`](report/main.pdf). To rebuild it on Ubuntu/WSL:

```bash
sudo apt install latexmk texlive-latex-extra texlive-fonts-recommended texlive-bibtex-extra texlive-lang-other
cd report
latexmk -pdf main.tex
```

Or upload the `report/` folder as a zip to [Overleaf](https://www.overleaf.com). Writing rules are in [`report/README.md`](report/README.md).
