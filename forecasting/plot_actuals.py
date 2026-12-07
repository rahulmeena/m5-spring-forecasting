"""Compare the two frozen M5 submissions with the organizers' daily outcomes."""
import base64
import gzip
import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "overnight"
WINDOWS = (("validation", 1914, "Public", "Apr 25 – May 22"),
           ("evaluation", 1942, "Private", "May 23 – Jun 19"))
LABELS = ("Actual sales", "Trial 1449 · consistency", "Trial 1384 · public best")
COLORS = ("#172d36", "#007c70", "#bd6025")
STYLES = ("-", "--", "-.")


def load_data():
    forecasts = []
    for folder, filename, check in ((OUT, "submission_consistent.csv", "consistency_submission_check.json"),
                                    (OUT, "submission.csv", "submission_check.json"),
                                    (ROOT / "research", "submission.csv", "submission_check.json")):
        path = folder / filename
        assert sha256(path.read_bytes()).hexdigest() == json.loads((folder / check).read_text())["sha256"]
        forecasts.append(pd.read_csv(path).set_index("id", verify_integrity=True))
    blocks, dates = [], []
    keys = ["item_id", "store_id"]
    with ZipFile(ROOT / "data/m5.zip") as archive:
        with archive.open("calendar.csv") as f:
            cal = pd.read_csv(f)["date"]
            assert cal.iloc[0] == "2011-01-29" and pd.to_datetime(cal).diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
        for stage, first_day, *_ in WINDOWS:
            with archive.open(f"sales_test_{stage}.csv") as f:
                frame = pd.read_csv(f).set_index(keys, verify_integrity=True).sort_index()
            if not blocks:
                meta = frame[["dept_id"]].reset_index()
            assert frame.index.equals(pd.MultiIndex.from_frame(meta[keys])) and len(meta) == 30490
            days = [f"d_{d}" for d in range(first_day, first_day + 28)]
            dates.append(cal.iloc[first_day - 1:first_day + 27].tolist())
            ids = meta.item_id + "_" + meta.store_id + "_" + stage
            actuals = frame[days].to_numpy(dtype="float64")
            series = [actuals] + [fc.loc[ids, [f"F{i}" for i in range(1, 29)]].to_numpy() for fc in forecasts]
            block = np.stack(series)
            assert block.shape == (4, 30490, 28) and np.isfinite(block).all() and block.min() >= 0
            blocks.append(block)
    return meta, np.stack(blocks), dates


def overview(meta, data, dates):
    data = data[:, :3]
    departments = sorted(meta.dept_id.unique())
    series = [data.sum(axis=2)] + [data[:, :, meta.dept_id.eq(d), :].sum(axis=2) for d in departments]
    np.testing.assert_allclose(sum(series[1:]), series[0], rtol=1e-10)
    days = np.arange(1, 29)
    for stage, (_, _, title, span) in enumerate(WINDOWS):
        fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
        fig.subplots_adjust(left=.081, right=.978, bottom=.085, top=.868, wspace=.18, hspace=.50)
        fig.text(.08, .972, f"{title} window  |  {span}, 2016", fontsize=22, fontweight="bold", color=COLORS[0], va="top")
        fig.text(.081, .934, "Daily units sold across all ten stores. Each panel has its own sales scale.", fontsize=11, color="#41525a")
        for ax, name, vals in zip(axes.flat, ["All departments"] + departments, series):
            for j in range(3):
                ax.plot(days, vals[stage, j], STYLES[j], color=COLORS[j], lw=(2.2 if j == 0 else 1.65),
                        marker="o" if j == 0 else None, ms=2.7, label=LABELS[j])
            lo, hi = vals.min(), vals.max()
            pad = (hi-lo)*.10
            ax.set_ylim(max(0, lo-pad), hi+pad)
            ax.set_xlim(1, 28)
            ax.set_title(name.replace("_", " "), loc="left", fontsize=11, fontweight="bold")
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#c4cdd1")
            ax.grid(axis="y", color="#dfe5e7", lw=.7)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
            ax.tick_params(axis="both", length=0, labelsize=8, labelcolor="#41525a")
            ticks = [1, 7, 14, 21, 28]
            ax.set_xticks(ticks, [pd.Timestamp(dates[stage][k-1]).strftime("%b %d") for k in ticks])
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.075, .920), frameon=False, ncol=3)
        fig.text(.081, .026, "Actuals from the archived M5 test files. Forecasts from the two frozen submissions.", color="#53646b", fontsize=9)
        fig.savefig(OUT / f"actuals_{title.lower()}.png", dpi=160, facecolor="white")
        plt.close(fig)


def explorer(meta, data, dates):
    # Single-file offline chart. Keep the archived daily counts exact and use float32 for display forecasts.
    def pack(array):
        return base64.b64encode(gzip.compress(array.astype("<f4").tobytes(), compresslevel=5, mtime=0)).decode()
    assert np.array_equal(data[:, 0], data[:, 0].astype("float32"))
    assert np.max(np.abs(data - data.astype("float32"))) < .001
    products = sorted(meta.item_id.unique())
    stores = sorted(meta.store_id.unique())
    assert all(meta.groupby("item_id").size() == len(stores))
    index = pd.MultiIndex.from_product([products, stores], names=["item_id", "store_id"])
    assert index.equals(pd.MultiIndex.from_frame(meta[["item_id", "store_id"]]))
    payload = dict(products=products, stores=stores, dept=meta.drop_duplicates("item_id").dept_id.tolist(),
                   dates=dates, values=pack(data))
    with urlopen("https://cdn.jsdelivr.net/npm/chart.js@4.4.8/dist/chart.umd.min.js", timeout=30) as lib:
        library = lib.read().decode()
    template = (ROOT / "forecast_explorer.html.in").read_text()
    html = template.replace("/* CHART_LIBRARY */", library).replace("/* FORECAST_DATA */", json.dumps(payload, separators=(",", ":")))
    (OUT / "forecast_explorer.html").write_text(html)


if __name__ == "__main__":
    meta, data, dates = load_data()
    overview(meta, data, dates)
    explorer(meta, data, dates)
