"""Compare two seasonal rules with a pooled direct LightGBM forecast on three M5 origins."""
import json
from pathlib import Path
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd

from baseline import HERE, HIST, KEY, LEVELS, scaled_errors

CUTOFFS = (1857, 1885, 1913)
TRAIN_ORIGINS = 52
CATEGORICAL = ["item", "store", "dept", "category", "weekday", "event"]
PARAMETERS = dict(objective="poisson", learning_rate=0.08, num_leaves=63,
                  min_data_in_leaf=150, max_bin=127, verbosity=-1,
                  num_threads=4, deterministic=True, force_col_wise=True, seed=42)
ROUNDS = 210


def read_data(forecast_days=0):
    with ZipFile(HERE / "data/m5.zip") as archive:
        def read(name, **kwargs):
            with archive.open(name + ".csv") as f:
                return pd.read_csv(f, **kwargs)

        hist = read("sales_train_validation", dtype=dict.fromkeys(HIST, "int16"))
        metadata = hist.drop(columns=HIST)
        ids = pd.MultiIndex.from_frame(metadata[KEY])
        assert len(ids) == 30490 and ids.is_unique
        held = read("sales_test_validation").set_index(KEY)
        assert held.index.is_unique and ids.difference(held.index).empty
        target_days = [f"d_{d}" for d in range(1914, 1942)]
        sales = np.ascontiguousarray(np.column_stack((hist[HIST].to_numpy(),
                                      held.loc[ids, target_days].to_numpy(dtype="int16"))))
        calendar = read("calendar").iloc[:sales.shape[1]+forecast_days].copy()
        prices = read("sell_prices", dtype={"item_id": "category", "store_id": "category",
                                            "wm_yr_wk": "int32", "sell_price": "float32"})
        week_values = pd.unique(calendar.wm_yr_wk)
        price = prices.pivot(index=KEY, columns="wm_yr_wk", values="sell_price")
        price = price.reindex(index=ids, columns=week_values).to_numpy(dtype="float32")
        calendar["week_index"] = pd.Index(week_values).get_indexer(calendar.wm_yr_wk)
        official = read("weights_validation")
    return metadata, sales, calendar, price, official


def seasonal_rules(history):
    weeks = history[:, -28:].reshape(len(history), 4, 7)
    return {"last_week": np.tile(weeks[:, -1], (1, 4)),
            "four_weekdays": np.tile(weeks.mean(axis=1), (1, 4))}


class Features:
    def __init__(self, meta, cal, price):
        self.rows = np.arange(len(meta))
        self.categories = {name: pd.Categorical(meta[key]).codes for name, key in
                           zip(CATEGORICAL[:4], ["item_id", "store_id", "dept_id", "cat_id"])}
        self.state = meta.state_id.map({"CA": 0, "TX": 1, "WI": 2}).to_numpy()
        dates = pd.to_datetime(cal.date).dt
        self.weekday = dates.dayofweek.to_numpy()
        self.month = dates.month.to_numpy()
        self.monthday = dates.day.to_numpy()
        self.event = pd.Categorical(cal.event_name_1.fillna("none")).codes
        self.snap = cal[["snap_CA", "snap_TX", "snap_WI"]].to_numpy()
        self.week = cal.week_index.to_numpy()
        self.price = price

    def at_origin(self, past):
        # past physically excludes all sales following this origin.
        n, cutoff = past.shape
        weeks = past[:, -56:].reshape(n, 8, 7)
        w = self.week[cutoff - 1] - 1  # use prices from completed retail weeks
        last28 = past[:, -28:]
        base = dict(self.categories, mean7=past[:, -7:].mean(1), mean28=last28.mean(1),
                    mean56=past[:, -56:].mean(1), mean112=past[:, -112:].mean(1),
                    nonzero28=(last28 > 0).mean(1), stdev28=last28.std(1),
                    price=self.price[:, w], price_change_4w=self.price[:, w]-self.price[:, w-4])
        mean4, mean8 = weeks[:, -4:].mean(1), weeks.mean(1)

        def make(h):
            h = np.broadcast_to(h, (n,))
            day = cutoff + h - 1
            dow = (h - 1) % 7
            cols = dict(base, horizon=h, weekday=self.weekday[day], month=self.month[day],
                        day_of_month=self.monthday[day], event=self.event[day],
                        snap=self.snap[day, self.state], last_weekday=weeks[self.rows, -1, dow],
                        weekday_mean4=mean4[self.rows, dow], weekday_mean8=mean8[self.rows, dow],
                        same_weekday_last_year=past[self.rows, day-364])
            return np.column_stack(list(cols.values())).astype("float32"), list(cols)
        return make


def train_blocks(sales, features, cutoffs=CUTOFFS):
    blocks = {}
    for origin in range(cutoffs[0]-28-7*(TRAIN_ORIGINS-1), cutoffs[-1]-28+1, 7):
        h = np.random.default_rng(origin).integers(1, 29, size=len(sales))
        x, names = features.at_origin(sales[:, :origin])(h)
        y = sales[np.arange(len(sales)), origin+h-1]
        blocks[origin] = (x, y)
    return blocks, names


def fit_predict(cutoff, sales, features, blocks, names):
    origins = range(cutoff-28-7*(TRAIN_ORIGINS-1), cutoff-28+1, 7)
    x, y = (np.concatenate([blocks[o][i] for o in origins]) for i in (0, 1))
    train = lgb.Dataset(x, label=y, feature_name=names, categorical_feature=CATEGORICAL)
    model = lgb.train(PARAMETERS, train, num_boost_round=ROUNDS)
    make = features.at_origin(sales[:, :cutoff])
    pred = np.column_stack([model.predict(make(h)[0], num_threads=4) for h in range(1, 29)])
    assert np.isfinite(pred).all() and (pred >= 0).all()
    return model, pred


def score(cutoff, meta, sales, calendar, price, official, forecasts):
    past = sales[:, :cutoff]
    actual = sales[:, cutoff:cutoff+28]
    prices = price[:, calendar.week_index.to_numpy()[cutoff-28:cutoff]]
    units = past[:, -28:]
    assert np.isfinite(prices[units > 0]).all()
    revenue = pd.Series(np.sum(units * np.nan_to_num(prices).astype("float64"), axis=1))
    meta = meta.assign(total="Total")
    history = pd.DataFrame(past)
    scores = {method: {} for method in forecasts}
    count = 0
    for level, cols in enumerate(LEVELS, 1):
        groups = [meta[c] for c in cols]
        grouped = history.groupby(groups, sort=False).sum()
        weights = revenue.groupby(groups, sort=False).sum().reindex(grouped.index)
        weights /= weights.sum()
        if cutoff == 1913:
            ref = official[official.Level_id == f"Level{level}"]
            ref = ref.set_index(["Agg_Level_1","Agg_Level_2"][:len(cols)]).weight
            np.testing.assert_allclose(weights, ref.reindex(weights.index), atol=2e-7)
        # Reuse the baseline's post-launch scaling, evaluating only series with weight.
        use = weights.to_numpy() > 0
        active_history = grouped.to_numpy()[use]
        inv_scale = scaled_errors(active_history, np.ones((len(active_history), 1)))
        for method, pred in forecasts.items():
            e = pd.DataFrame(pred-actual).groupby(groups, sort=False).sum().reindex(grouped.index)
            rmsse = np.sqrt(np.mean(e.to_numpy(dtype="float64")[use]**2, axis=1)) * inv_scale
            scores[method][f"level_{level}"] = float(weights.to_numpy()[use] @ rmsse)
        count += len(grouped)
    assert count == 42840
    return {key: {"wrmsse": float(np.mean(list(v.values()))), "levels": v}
            for key, v in scores.items()}


def main():
    meta, sales, cal, price, official = read_data()
    features = Features(meta, cal, price)
    blocks, names = train_blocks(sales, features)
    folds = []
    for cutoff in CUTOFFS:
        print(f"Fitting through d_{cutoff}", flush=True)
        model, pred = fit_predict(cutoff, sales, features, blocks, names)
        forecasts = dict(seasonal_rules(sales[:, :cutoff]), lightgbm=pred)
        scores = score(cutoff, meta, sales, cal, price, official, forecasts)
        first_week = {method: forecast[0, :7].tolist() for method, forecast in forecasts.items()}
        folds.append(dict(cutoff=cutoff, start=cal.date.iloc[cutoff], end=cal.date.iloc[cutoff+27],
                          scores=scores, example=dict(item=meta.item_id[0], store=meta.store_id[0],
                          actual=sales[0, cutoff:cutoff+7].tolist(), forecasts=first_week)))
        print({k: round(v["wrmsse"], 6) for k,v in scores.items()}, flush=True)
    expected = json.loads((HERE/"baseline_result.json").read_text())["wrmsse"]
    assert np.isclose(scores["last_week"]["wrmsse"], expected, atol=1e-7, rtol=0)
    out = HERE / "comparison"
    out.mkdir(exist_ok=True)
    model.save_model(str(out/"lightgbm.txt"))
    for method in ("four_weekdays", "lightgbm"):
        fc = pd.DataFrame(forecasts[method], columns=[f"F{i}" for i in range(1, 29)])
        pd.concat([meta[KEY], fc], axis=1).to_csv(out/f"{method}_public_validation.csv.gz",
                                                  index=False, float_format="%.8g")
    result = dict(folds=folds, mean_wrmsse={m: float(np.mean([f["scores"][m]["wrmsse"] for f in folds]))
                                            for m in forecasts}, train_rows_per_fold=TRAIN_ORIGINS*len(meta),
                  parameters=PARAMETERS, rounds=ROUNDS, features=names, lightgbm_version=lgb.__version__)
    (out/"scores.json").write_text(json.dumps(result, indent=2)+"\n")
    print("Saved", out, flush=True)


if __name__ == "__main__":
    main()
