
## Integrate into the original team report without replacing teammates' sections
1. Copy sections/baseline_method.tex and sections/baseline_results.tex to the original report/sections directory.
2. In sections/04_modeling.tex, replace only the existing Baseline Models section (including its subsections) with \input{sections/baseline_method}. Leave the other models and text unchanged.
3. In sections/05_results.tex, insert \input{sections/baseline_results} where baseline results belong; remove only duplicate baseline-specific text/tables. Keep the team's non-baseline results. Cross-model comparisons must use an identical test protocol; other models were not rerun here.
4. Copy the three PNG files from figures/ to the original report/figures directory; merge bibliography entries by key, without deleting existing references. The original main.tex already provides natbib and the fig macro.
5. Evidence CSVs and JSON are actual notebook run artifacts. The primary results retain the original project test mask (16,615 scored hours). The alternate filling policy is sensitivity analysis only.
6. Place the separately supplied 03_baselines.ipynb at the original project root. Do not replace any other notebook, shared utility or dataset. Run 03 after original data preprocessing. Outputs go to results/baseline_03; the notebook can create params/ridge.json if absent, while preserving an existing conflicting configuration.
