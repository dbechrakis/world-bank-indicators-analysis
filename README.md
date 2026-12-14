# World Bank Indicators: Statistical & Multivariate Analysis

[![Evidence checks](https://github.com/dbechrakis/world-bank-indicators-analysis/actions/workflows/evidence.yml/badge.svg)](https://github.com/dbechrakis/world-bank-indicators-analysis/actions/workflows/evidence.yml)

**What separates countries that make nuclear power from those that do not? And do popular factorisation methods find real patterns, or just noise?** Six World Bank indicators across 203 countries, analysed with statistics, SQL and unsupervised learning, then stress-tested.

## Key findings

- **Nuclear power is a threshold, not a gradient.** Only 32 of 203 countries produce any, and economy size predicts which ones well (AUC 0.91). Among producers, the highest shares sit in mid-sized economies: France 69%, Slovakia 56%, Ukraine 53%.
- **Renewables rise and then fall with economy size.** The median renewable share of final energy goes 11.9%, 25.7%, 30.5%, 23.7%, 13.2% from the smallest to the largest economies. A single correlation (−0.04) misses the pattern completely.
- **The factorisation finds structure that is real but weak.** Rank-2 NMF beats all 40 shuffled copies of the data, so it is not chance. The gain is only about 4% of the error, and a country's own average predicts held-out values better than any tensor model.

That last check is the point of the project. Many analyses would label the NMF components as "groups of indicators". Here they are tested against shuffled data, resampling and a holdout before anyone reads them.

![NMF against shuffled columns and held-out PARAFAC error](outputs/structure_checks.png)

## What is inside

- **Data preparation:** country names standardised, mapped to continents and reshaped to a long analytical table.
- **Statistics:** regional and decade comparisons, correlation, Z-score and IQR outlier detection.
- **Unsupervised learning:** NMF and PARAFAC tensor decomposition (country × year × indicator).
- **SQL:** a SQLite database of 10,095 country-indicator-year observations for regional queries.

**Stack:** Python · pandas · NumPy · scikit-learn · TensorLy · SQLite · Matplotlib

## Run it

```bash
pip install -r requirements.txt
python scripts/world_bank_analysis.py
python sql/build_database.py
python scripts/structure_analysis.py      # about 15 seconds
python -m unittest discover -s tests -v
```

## Limits

Descriptive only, with no causal claim. Ten-year country means hide trends. GDP is in current US$, so it measures economy size and not income per person. The panel is unbalanced, with 78% of cells observed.

## Go deeper

[Full write-up and method](DETAILS.md) · [All numbers](outputs/structure_findings.json) · [Validation](VALIDATION.md)

Built by [Dimitris Bechrakis](https://github.com/dbechrakis), MSc Data Science, The American College of Greece · see [LICENSING.md](LICENSING.md)
