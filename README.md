# World Bank Indicators: Pattern or Noise?

[![Evidence checks](https://github.com/dbechrakis/world-bank-indicators-analysis/actions/workflows/evidence.yml/badge.svg)](https://github.com/dbechrakis/world-bank-indicators-analysis/actions/workflows/evidence.yml)

**What separates countries that make nuclear power from those that do not? And when a method finds "groups" in the data, are they real?** Six World Bank indicators across 203 countries, in Python and SQL.

## Key findings

- **Nuclear power is yes or no, not more or less.** Only 32 of 203 countries produce any, and the size of the economy predicts well which ones (AUC 0.91). But the highest shares are in mid-sized economies: France 69%, Slovakia 56%, Ukraine 53%.
- **Renewables rise and then fall with economy size.** From the smallest to the largest economies the median share goes 11.9%, 25.7%, 30.5%, 23.7%, 13.2%. A single correlation (−0.04) misses this completely.
- **The groups are real but weak.** Pattern-finding (NMF) beats all 40 shuffled copies of the data, so it is not chance. But it cuts the error by only about 4%, and a country's own average predicts hidden values better than any of the complex models.

That last check is the point of the project. Many analyses would stop at naming the groups. Here they are tested against shuffled and hidden data first.

![NMF against shuffled columns and held-out PARAFAC error](outputs/structure_checks.png)

## What is inside

- **Statistics:** comparisons by region and decade, correlations and outliers.
- **Pattern finding:** NMF and PARAFAC (country × year × indicator).
- **SQL:** a database of 10,095 observations for regional questions.

## Run it

```bash
pip install -r requirements.txt
python scripts/world_bank_analysis.py
python sql/build_database.py
python scripts/structure_analysis.py      # about 15 seconds
python -m unittest discover -s tests -v
```

## Limits

- **It describes, it does not explain.** Nothing here shows a cause.
- **Ten-year averages hide trends,** and 22% of the values are missing.
- **GDP measures the size of an economy,** not how rich its people are.

**Go deeper:** [Full write-up and method](DETAILS.md) · [All numbers](outputs/structure_findings.json) · [Validation](VALIDATION.md)

Built by [Dimitris Bechrakis](https://github.com/dbechrakis), MSc Data Science, The American College of Greece · see [LICENSING.md](LICENSING.md)
