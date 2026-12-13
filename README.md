# electricity-demand-prediction

Hourly electricity demand forecasting for New York City (NYISO Zone J), using EIA demand data and Open-Meteo weather data.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then set EIA_API_KEY (free: https://www.eia.gov/opendata/register.php)
```

Run [`01_data_collection_and_cleaning.ipynb`](01_data_collection_and_cleaning.ipynb). It downloads raw data to `data/raw/` and writes the cleaned dataset and `train.csv` / `val.csv` / `test.csv` to `data/processed/`.

## Report (LaTeX)

Source is in [`report/`](report/); chapter assignments and writing rules are in [`report/README.md`](report/README.md).

Install (Ubuntu/WSL):

```bash
sudo apt install texlive-latex-extra texlive-fonts-recommended texlive-bibtex-extra texlive-lang-other latexmk
```

Build `report/main.pdf`:

```bash
cd report
latexmk -pdf main.tex   # latexmk -c removes build files
```

Or upload a zip of `report/` to [Overleaf](https://www.overleaf.com) (New Project → Upload Project).

Notes:
- Missing figures in `report/figures/` show as gray placeholders; see `report/figures/README.md` for expected names.
- Before submitting, hide the checklist page: in `main.tex`, comment out `\showplantrue` and uncomment `\showplanfalse`.
- Ask before adding new LaTeX packages to `main.tex`.
- `Encoding scheme T5 unknown` → install `texlive-lang-other`. `??` or `[?]` in the PDF → run `latexmk` again.
