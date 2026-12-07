"""Run the weekly seasonal-naive M5 benchmark on the original public validation window.

Requires numpy, pandas and the archive at
https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip
Place the archive in data/m5.zip next to this script, then run python3 baseline.py.
"""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
KEY = ["item_id", "store_id"]
HIST = [f"d_{i}" for i in range(1, 1914)]
FUTURE = [f"d_{i}" for i in range(1914, 1942)]
LEVELS = [
    ["total"], ["state_id"], ["store_id"], ["cat_id"], ["dept_id"],
    ["state_id", "cat_id"], ["state_id", "dept_id"], ["store_id", "cat_id"],
    ["store_id", "dept_id"], ["item_id"], ["state_id", "item_id"], KEY,
]


def repeat_last_week(history):
    """Forecast all four weeks using the seven observations available at the cutoff."""
    return np.tile(history[HIST[-7:]].to_numpy(), (1, 4))


def scaled_errors(history, errors):
    # Measure changes from the first nonzero observation. Later zero-sale days count.
    scales = np.empty(len(history))
    for start in range(0, len(history), 256):
        part = history[start:start + 256].astype("float64")
        first = (part != 0).argmax(axis=1)
        count = part.shape[1] - 1 - first
        diffs = np.diff(part, axis=1)
        diffs[np.arange(diffs.shape[1]) < first[:, None]] = 0
        scales[start:start + len(part)] = np.sum(diffs**2, axis=1) / count
    if not (np.isfinite(scales) & (scales > 0)).all():
        raise ValueError("Undefined scale on the validation fold")
    return np.sqrt(np.mean(errors.astype("float64") ** 2, axis=1) / scales)


def main():
    with ZipFile(HERE / "data/m5.zip") as data:
        with data.open("sales_train_validation.csv") as f:
            history = pd.read_csv(f, dtype=dict.fromkeys(HIST, "int16"))
        preds = repeat_last_week(history)
        with data.open("sales_test_validation.csv") as f:
            truth = pd.read_csv(f).set_index(KEY)
        with data.open("weights_validation.csv") as f:
            weights = pd.read_csv(f)

    ids = pd.MultiIndex.from_frame(history[KEY])
    assert len(ids) == 30490 and ids.is_unique and truth.index.is_unique
    assert ids.difference(truth.index).empty and len(truth) == len(ids)
    actual = truth.loc[ids, FUTURE].to_numpy()
    errors = pd.DataFrame(preds - actual, index=history.index)
    history["total"] = "Total"

    scores = {}
    series_count = 0
    for level, cols in enumerate(LEVELS, start=1):
        groups = [history[col] for col in cols]
        totals = history.groupby(cols, sort=False)[HIST].sum()
        grouped_errors = errors.groupby(groups, sort=False).sum().reindex(totals.index)
        rmsse = scaled_errors(totals.to_numpy(), grouped_errors.to_numpy())
        w = weights.loc[weights.Level_id == f"Level{level}"]
        weight_keys = ["Agg_Level_1", "Agg_Level_2"][:len(cols)]
        w = w.set_index(weight_keys)["weight"].reindex(totals.index)
        assert w.notna().all() and np.isclose(w.sum(), 1)
        scores[f"level_{level}"] = float(w.to_numpy() @ rmsse)
        series_count += len(totals)
    assert series_count == 42840 and np.isfinite(list(scores.values())).all()
    result = {
        "method": "Repeat the last observed week four times",
        "training_through": "d_1913", "validation": ["d_1914", "d_1941"],
        "forecast_count": int(preds.size), "scored_series": series_count,
        "wrmsse": float(np.mean(list(scores.values()))),
        "levels": scores,
        "example": {"item": ids[0][0], "store": ids[0][1],
                    "last_week": preds[0, :7].tolist(),
                    "first_forecast_week": preds[0, :7].tolist(),
                    "first_actual_week": actual[0, :7].tolist()},
    }
    print(json.dumps(result, indent=2))
    (HERE / "baseline_result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
