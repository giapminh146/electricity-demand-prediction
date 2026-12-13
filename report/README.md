# Report: how to work on it

## Who writes what

| File | Chapter | Owner | Status |
|---|---|---|---|
| `sections/00_cover.tex` | Cover | | Add names, IDs, school |
| `sections/01_introduction.tex` | 1. Introduction | | Drafted: polish only |
| `sections/02_data.tex` | 2. Data Acquisition and Preprocessing | | Drafted: add pipeline + split figures, check numbers |
| `sections/03_eda.tex` | 3. EDA (training set) | | To write |
| `sections/04_modeling.tex` | 4. Modeling | | Drafted: add tuning plots, fill selected hyperparameters |
| `sections/05_results.tex` | 5. Results and Discussion | | To fill after experiments (limitations drafted) |
| `sections/06_conclusion.tex` | 6. Conclusion and Future Work | | Write last (future work drafted) |
| `sections/appendix_*.tex` | Appendices | | Feature list done; fill team table |

Gray `[TODO: ...]` text in the PDF marks what is still missing. A gray `–` in a table is a number still to fill.
The last page of the PDF ("Experiment Checklist") says which experiment fills which table.

## Rules (so the chapters look like one report)

**Edit only your own file.** Do not change `main.tex` (packages, macros); ask first if you need a new package.

**Figures**
- Save as PNG (dpi 200+) in `figures/`, using the file names already in the `.tex` files.
- Insert with: `\fig{file.png}{Caption.}{fig:label}{0.8}` (last number = width as a fraction of the page).
  Until the file exists, a placeholder box is shown.
- Every figure must be mentioned in the text: `\cref{fig:label}`.

**Tables**
- Use `booktabs`: `\toprule`, `\midrule`, `\bottomrule`; no vertical lines.
- Caption above the table. Units in the header, e.g. `MAE (MWh)`.
- Numbers: MWh with no decimals (`5\,634`), MAPE with 2 decimals, skill with 3 decimals.

**Labels and references**
- Prefixes: `ch:` chapter, `sec:` section, `fig:` figure, `tab:` table, `eq:` equation, `app:` appendix.
- Refer with `\cref{...}` (writes "Figure 3", "Table 2" automatically). Start of a sentence: `\Cref{...}`.
- Cite with `\citep{key}`; add new sources to `references.bib`.

**Writing**
- English, "we", present tense for what the report shows ("Table 2 shows…"), past tense for what we did ("We removed…").
- Terms: *demand* (not load/consumption), *validation set*, *test set*, *feature*, *same hour last week* baseline, *imputed hours*.
- Under every figure or table: 2–4 sentences on what it shows and why it matters.
- Do not report anything chosen using the test set.

## Compile

```bash
sudo apt install texlive-latex-extra texlive-fonts-recommended texlive-bibtex-extra texlive-lang-other latexmk
latexmk -pdf main.tex      # output: main.pdf
latexmk -c                 # remove build files
```
Or upload the whole folder as a zip to Overleaf (New Project → Upload Project).

Before submitting: set `\showplanfalse` in `main.tex` to hide the experiment checklist.
