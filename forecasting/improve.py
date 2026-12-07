"""Forecast store–department totals and reconcile the original LightGBM forecasts.

Run after compare.py, in the same environment. Select reconciliation strength on
the first two windows, then apply that fixed choice to public validation.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from compare import (CUTOFFS, HERE, KEY, Features, fit_predict, read_data, score,
                     train_blocks)

GROUP = ["store_id", "dept_id"]
STRENGTHS = (0.0, 0.5, 1.0)
OUT = HERE / "improved"
ROUNDS = 200
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=31,
              min_data_in_leaf=80, num_threads=4, seed=42, verbosity=-1,
              deterministic=True, force_col_wise=True)
CATEGORICAL = ["store", "department", "weekday", "event", "nearby_event"]


class GroupFeatures:
    def __init__(self, groups, calendar):
        self.groups = groups
        self.store = pd.Categorical(groups.store_id).codes
        self.dept = pd.Categorical(groups.dept_id).codes
        self.state = groups.store_id.str[:2].map({"CA": 0, "TX": 1, "WI": 2}).to_numpy()
        self.snap = calendar[["snap_CA", "snap_TX", "snap_WI"]].to_numpy()
        dates = pd.to_datetime(calendar.date).dt
        self.weekday, self.monthday, self.month = (dates.dayofweek.to_numpy(),
                                                   dates.day.to_numpy(), dates.month.to_numpy())
        self.year_day = dates.dayofyear.to_numpy()
        # If two events coincide, give major US retail dates priority in this feature.
        priority = {"Christmas", "Easter", "Thanksgiving", "Mother's day", "SuperBowl",
                    "NewYear", "IndependenceDay", "LaborDay", "MemorialDay"}
        events = [next((e for e in pair if e in priority), pair[0])
                  for pair in calendar[["event_name_1", "event_name_2"]].fillna("").to_numpy()]
        self.event = pd.Categorical(events).codes
        self.near = np.full(len(events), -1)
        self.offset = np.full(len(events), 7)
        self.analogue = np.full(len(events), -1)
        last_seen = {}
        for day in range(len(events)):
            for offset in (0, -1, 1, -2, 2):
                anchor = day - offset
                if 0 <= anchor < len(events) and events[anchor]:
                    self.near[day] = self.event[anchor]
                    self.offset[day] = offset
                    key = (events[anchor], offset)
                    if key in last_seen:
                        self.analogue[day] = last_seen[key]
                    last_seen[key] = day
                    break

    def make(self, past):
        n, cutoff = past.shape
        day = np.arange(cutoff, cutoff + 28)
        # All origins are Sundays. First output column corresponds to Monday.
        weeks = past[:, -112:].reshape(n, 16, 7)
        scale = np.maximum(past[:, -28:].mean(axis=1, keepdims=True), 1.0)
        features = {}

        def put(name, values):
            features[name] = np.broadcast_to(values, (n, 28)).ravel()

        def daily_mean(a, b):
            return past[:, cutoff-a:cutoff-b if b else cutoff].mean(1, keepdims=True)

        put("store", self.store[:, None])
        put("department", self.dept[:, None])
        put("horizon", np.arange(1, 29))
        put("weekday", self.weekday[day])
        put("month", self.month[day])
        put("monthday", self.monthday[day])
        put("season_sin", np.sin(2*np.pi*self.year_day[day]/365.25))
        put("season_cos", np.cos(2*np.pi*self.year_day[day]/365.25))
        put("snap", self.snap[day[None, :], self.state[:, None]])
        put("event", self.event[day])
        put("nearby_event", self.near[day])
        put("event_offset", self.offset[day])
        put("level", np.log1p(scale))
        for a,b in ((7,0),(14,0),(56,28),(112,56)):
            put(f"mean_{a}_{b}", daily_mean(a,b)/scale)
        for span in (4, 8, 16):
            put(f"weekday_{span}w", np.tile(weeks[:, -span:].mean(1), (1, 4))/scale)
        last_year = past[:, day-364]
        year_ref = np.maximum(past[:, cutoff-392:cutoff-364].mean(1, keepdims=True), 1.0)
        put("prev_year_day", last_year/year_ref)
        put("prev_year_weekday_smooth", sum(past[:, day-364+j] for j in (-14,-7,0,7,14))
            / (5*year_ref))
        # How unusual was the equivalent holiday/day relative to its preceding weekdays?
        # Only use analogous dates which are already observable at the forecast origin.
        analog = self.analogue[day]
        valid = (analog >= 56) & (analog < cutoff)
        lift = np.full((n, 28), np.nan)
        when = analog[valid]
        if len(when):
            normal = sum(past[:, when-7*j] for j in range(1,9))/8
            lift[:,valid] = past[:, when] / np.maximum(normal, 1)
        put("prior_event_weekday_ratio", lift)
        return pd.DataFrame(features, dtype="float32"), scale


def forecast_groups(cutoff, totals, features, *, origins=156, params=None, rounds=ROUNDS):
    blocks, labels = [], []
    # Start after enough history for every annual feature. A target at h=28 is
    # observed before fitting only when its origin is at least 28 days earlier.
    for origin in range(cutoff-28-7*(origins-1), cutoff-27, 7):
        x, scale = features.make(totals[:, :origin])
        blocks.append(x)
        labels.append((totals[:, origin:origin+28]/scale).ravel())
    x_train = pd.concat(blocks, ignore_index=True)
    data = lgb.Dataset(x_train, label=np.concatenate(labels), categorical_feature=CATEGORICAL)
    model = lgb.train(PARAMS if params is None else params, data, num_boost_round=rounds)
    x, scale = features.make(totals[:, :cutoff])
    forecast = np.maximum(0, model.predict(x, num_threads=4).reshape(len(totals), 28)) * scale
    return model, forecast


def previous_forecast(cutoff, meta, sales, calendar, price):
    public_file = HERE / "comparison/lightgbm_public_validation.csv.gz"
    if cutoff == CUTOFFS[-1] and public_file.exists():
        saved = pd.read_csv(public_file)
        assert saved[KEY].equals(meta[KEY])
        return saved.drop(columns=KEY).to_numpy()
    # Refit the exact original method to produce the two development forecasts.
    cache = HERE / "data/original_forecasts" / f"{cutoff}.npy"
    if cache.exists():
        return np.load(cache, allow_pickle=False)
    features = Features(meta, calendar, price)
    blocks, names = train_blocks(sales[:, :cutoff], features, (cutoff,))
    _, pred = fit_predict(cutoff, sales, features, blocks, names)
    return pred


def reconcile(original, group_index, group_fc, strength):
    sums = np.zeros_like(group_fc)
    np.add.at(sums, group_index, original)
    assert (sums > 0).all()
    target = (1-strength)*sums + strength*group_fc
    pred = original * (target/sums)[group_index]
    check = np.zeros_like(target)
    np.add.at(check, group_index, pred)
    np.testing.assert_allclose(check, target, rtol=1e-9)
    assert np.isfinite(pred).all() and (pred >= 0).all()
    return pred


def main():
    meta, sales, cal, price, official = read_data()
    gidx, unique = pd.factorize(pd.MultiIndex.from_frame(meta[GROUP]), sort=True)
    groups = unique.to_frame(index=False)
    groups.columns = GROUP
    totals = np.zeros((len(groups), sales.shape[1]), dtype="float64")
    np.add.at(totals, gidx, sales)
    features = GroupFeatures(groups, cal)
    old = json.loads((HERE/"comparison/scores.json").read_text())
    folds = []
    OUT.mkdir(exist_ok=True)
    for i,cutoff in enumerate(CUTOFFS):
        public = i == len(CUTOFFS)-1
        if public:
            dev = {s: float(np.mean([f["scores"][str(s)]["wrmsse"] for f in folds]))
                   for s in STRENGTHS}
            selected = min(STRENGTHS, key=dev.get)
            print("Development means:",dev,"selected:",selected,flush=True)
        model, group_fc = forecast_groups(cutoff, totals, features)
        base = previous_forecast(cutoff, meta, sales, cal, price)
        strengths = sorted({0.0, selected}) if public else STRENGTHS
        forecasts = {str(s): reconcile(base,gidx,group_fc,s) for s in strengths}
        scores = score(cutoff, meta, sales, cal, price, official, forecasts)
        np.testing.assert_allclose(scores["0.0"]["wrmsse"],
                                   old["folds"][i]["scores"]["lightgbm"]["wrmsse"],atol=1e-7)
        print(cutoff,{s:v["wrmsse"] for s,v in scores.items()},flush=True)
        folds.append(dict(cutoff=cutoff,start=cal.date.iloc[cutoff],end=cal.date.iloc[cutoff+27],
                          scores=scores))
    pred = forecasts[str(selected)]
    model.save_model(str(OUT/"store_department_model.txt"))
    cols = [f"F{i}" for i in range(1,29)]
    pd.concat([meta[KEY],pd.DataFrame(pred,columns=cols)],axis=1).to_csv(
        OUT/"public_validation.csv.gz",index=False,float_format="%.10g")
    pd.concat([groups,pd.DataFrame(group_fc,columns=cols)],axis=1).to_csv(
        OUT/"store_department_forecasts.csv",index=False)
    day = 0
    example = dict(store=meta.store_id[0],department=meta.dept_id[0],item=meta.item_id[0],
                   date=cal.date.iloc[cutoff+day], base_item=float(base[0,day]),
                   revised_item=float(pred[0,day]),actual_item=int(sales[0,cutoff+day]),
                   base_group=float(base[gidx==gidx[0],day].sum()),
                   target_group=float(group_fc[gidx[0],day]), actual_group=float(totals[gidx[0],cutoff+day]))
    (OUT/"scores.json").write_text(json.dumps(dict(folds=folds, selected_strength=selected,
        development_mean=dev, example=example, params=PARAMS, rounds=ROUNDS),indent=2)+"\n")


if __name__ == "__main__":
    main()
