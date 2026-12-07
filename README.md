# M5 retail forecasting · Spring experiment

This is the code behind the **1,512-trial M5 retail forecasting report**. The task was to predict the next 28 days of unit sales for 3,049 Walmart products in 10 stores. One recipe cut public-month error by 19.3% relative to the LightGBM benchmark. A different recipe, chosen for consistency across three months, performed better on the following month. [Open the interactive report](https://m5-retail-forecast-study.rahulmeena155.chatgpt.site) · [Read the PDF](results/M5_Retail_Forecasting_Report.pdf)

## What happened on the next month?

Each column is a separate 28-day forecast in 2016. Each forecast uses actual sales only through the day before that window. **WRMSSE** means weighted root mean squared scaled error. It measures errors relative to the historical variation of each sales series, weights them by recent revenue, and averages across the 12 retail hierarchy levels. Lower is better.

| Forecast | Feb 29–Mar 27 | Mar 28–Apr 24 | Apr 25–May 22 · public | May 23–Jun 19 · private |
|---|---:|---:|---:|---:|
| Reconciled LightGBM · trial 1 | 0.62737 | 0.52519 | 0.56718 | 0.59610 |
| Public-optimized · trial 1,384 | 0.59466 | 0.55885 | **0.45767** | 0.69204 |
| Consistency-selected · trial 1,449 | **0.57649** | **0.49576** | 0.53621 | **0.59044** |

The search repeatedly rewarded improvements on April 25–May 22. Trial 1,384 won that comparison, but its advantage disappeared in the next window. Trial 1,449 beat LightGBM in all three tuning windows and narrowly beat it again on the private month. This is evidence of selection overfitting to the public window. One private month gives a limited estimate of future performance.

For context, we inserted each locally reproduced score into the historical rankings. The public-optimized forecast would have placed **26th publicly and 525th privately**. The consistency-selected forecast would have placed **1,978th publicly and 79th privately**. The public comparison uses submissions through May 31, 2020, before public targets became available for final-phase training. The private comparison uses the 5,558 teams ranked at the final deadline. These are retrospective placements. [Historical public comparison](results/public-board.json) · [Historical private comparison](results/private-board.json) · [Per-level scoring audit](results/audit.json)

## How the forecasts were built

1. **Start with something simple.** For a Monday forecast, average the last four observed Mondays. This gave 0.75242 on the public month. A shared item-level LightGBM learned from all 30,490 item–store series and reached 0.63777. A second model forecast each store–department total. Adjusting the items proportionally to match those totals lowered error to 0.56718. [Baseline comparisons](results/baseline_scores.json) · [LightGBM features](forecasting/compare.py) · [Reconciliation](forecasting/improve.py)
2. **Try a change and measure it.** A recipe specifies which components to use and how to combine their forecasts. Experiments tried an 84-day patch transformer, recursive and direct sales models, intermittent-demand forecasts, historical analogues, calendar effects and different ways of distributing sales across items and days. Components were cached and reused, so a trial could test a new blend without fitting each model again. [Proposal and evaluation code](forecasting/overnight_run.py) · [Transformer](forecasting/patch_forecaster.py) · [All 1,512 recipes](results/trials.jsonl)
3. **Choose two forecasts before opening the private outcomes.** Trial 1,384 had the lowest public error. Its final change borrowed a challenger's pattern for how a department's sales were distributed across weekdays. The consistency rule divided each recipe's error by LightGBM's error on the same window and chose the recipe with the smallest worst ratio across the three windows. It selected trial 1,449, which blended trial 432 at **88.92%** with trial 977 at **11.08%**. That weight was fitted on the first two windows. Both winners were refit with observations through May 22 to predict the next 28 days. [Finalist recipes](results/selected-recipes.json) · [Frozen consistency rule](results/consistency_selection.json)

![Spring search progress with the public score and earlier validation scores for each trial](results/progress.png)

Each trial has a public score and a blue point giving its mean error across the two earlier windows. The green steps track the best public score so far. Late in the search the public record kept improving while earlier-window errors often stayed higher. To see the effect in units sold, compare each forecast with the actual daily demand. [Public-month department charts](results/actuals_public.png) · [Private-month department charts](results/actuals_private.png)

## Reproduce the results

**Check both selections in seconds.** From the repository root, run the following with Python 3. It reapplies both selection rules to the trial log, checks the records used by the website and verifies the two original forecast files by SHA-256. It needs no downloads or third-party packages.

```bash
python3 scripts/verify_results.py
```

**Score the frozen forecasts against actual sales.** The following uses Python 3.12 on macOS or Linux. The public M5 archive includes the held-out sales and hierarchy weights for both competition phases. [M5 competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy) · [Dataset mirror](https://github.com/Nixtla/m5-forecasts/tree/main/datasets)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 pandas==2.2.3
mkdir -p forecasting/data
curl --fail --location --retry 3 \
  https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip \
  --output forecasting/data/m5.zip
python scripts/score_forecasts.py
```

That command scores both archived CSVs at all 12 hierarchy levels. Each file contains 60,980 rows, one public and one private row for each item–store pair, with 28 daily predictions per row. [Public-optimized forecast](results/submission.csv.gz) · [Consistency-selected forecast](results/submission_consistent.csv.gz)

**Run the models.** Install the remaining packages in the same environment. On macOS, LightGBM needs an OpenMP runtime, available with `brew install libomp`. The patch transformer can use Apple MPS or fall back to CPU.

```bash
python -m pip install -r requirements.txt

# Refit the LightGBM benchmark. Expected public score: 0.56718.
python forecasting/overnight_replay.py --trial 1 --window public

# Replay a finalist at one forecast origin.
python forecasting/overnight_replay.py --trial 1449 --window public

# Start a fresh six-hour search.
python forecasting/overnight_run.py --hours 6
```

The replay accepts `first`, `second` and `public` for the three tuning windows. The search writes its working files to `forecasting/overnight/`. Its trial order depends on wall time and incoming proposals. To inspect the exact sequence behind the website, use the [recorded trial table](results/trials.csv) and [submitted proposals](results/proposals.jsonl).
