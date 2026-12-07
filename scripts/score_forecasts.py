"""Rescore the archived forecasts against historical daily sales and official M5 weights."""
import argparse
import sys
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
import pandas as pd

from verify_results import RESULTS, read_json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "forecasting"))
from baseline import KEY
from final_audit import grade


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    audit = read_json(RESULTS / "audit.json")
    consistent = read_json(RESULTS / "consistency_selection.json")
    forecasts = [
        ("Public-optimized", RESULTS / "submission.csv.gz",
         [audit["validation"]["wrmsse"], audit["evaluation"]["wrmsse"]]),
        ("Consistency-selected", RESULTS / "submission_consistent.csv.gz",
         [consistent["public"], audit["consistency_evaluation"]["wrmsse"]]),
    ]
    archive = ROOT / "forecasting/data/m5.zip"
    if not archive.exists():
        parser.exit(2, "Place the M5 archive in forecasting/data/m5.zip as described in the README.\n")
    with ZipFile(archive) as z:
        for i, (stage, cutoff) in enumerate([("validation", 1913), ("evaluation", 1941)]):
            days = [f"d_{j}" for j in range(1, cutoff + 1)]
            with z.open(f"sales_train_{stage}.csv") as f:
                history = pd.read_csv(f, dtype=dict.fromkeys(days, "int16"))
            with z.open(f"sales_test_{stage}.csv") as f:
                actual = pd.read_csv(f).set_index(KEY)
            with z.open(f"weights_{stage}.csv") as f:
                weights = pd.read_csv(f)
            for tag, path, expected in forecasts:
                frame = pd.read_csv(path, index_col="id")
                assert frame.index.is_unique and frame.shape == (60980, 28)
                assert list(frame.columns) == [f"F{j}" for j in range(1, 29)]
                levels = grade(frame, stage, cutoff, history, actual, weights, days)
                score = mean(levels.values())
                np.testing.assert_allclose(score, expected[i], rtol=0, atol=3e-7)
                print(f"{tag:20} {stage:12} {score:.8f}", flush=True)


if __name__ == "__main__":
    main()
