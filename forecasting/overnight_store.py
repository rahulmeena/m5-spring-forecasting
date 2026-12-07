"""Forecast a week at a time with store-specific trees and cross-store product history."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from compare import PARAMETERS


def weekly_stores(meta, past, cal, price, settings):
    cutoff = past.shape[1]
    n_series = len(meta)
    days = pd.to_datetime(cal.date).dt
    weekday = days.dayofweek.to_numpy()
    assert weekday[cutoff] == 0
    month = days.month.to_numpy()
    dom = days.day.to_numpy()
    special = pd.Categorical(cal.event_name_1.fillna("none")).codes
    special2 = pd.Categorical(cal.event_name_2.fillna("none")).codes
    week = cal.week_index.to_numpy()
    state = meta.state_id.map({"CA": 0, "TX": 1, "WI": 2}).to_numpy()
    snap = cal[["snap_CA", "snap_TX", "snap_WI"]].to_numpy()
    store = pd.Categorical(meta.store_id).codes
    product = pd.Categorical(meta.item_id).codes
    dept = pd.Categorical(meta.dept_id).codes

    local = np.zeros((n_series, cutoff + 28), dtype="float32")
    local[:, :cutoff] = past
    national = np.zeros((int(product.max()) + 1, cutoff + 28), dtype="float32")
    np.add.at(national, product, local)
    cumulative = np.zeros((n_series, cutoff + 29), dtype="float32")
    np.cumsum(local, axis=1, out=cumulative[:, 1:])
    national_cumulative = np.zeros((len(national), cutoff + 29), dtype="float32")
    np.cumsum(national, axis=1, out=national_cumulative[:, 1:])

    moments=settings.get("expected_counts")
    probability=np.zeros((n_series,28),dtype="float32")
    last=past[:,-112:]
    empirical=np.clip((last.var(1)-last.mean(1))/(last.mean(1)**2+.3),.025,4.)

    def features(ids, t):
        anchor = t - weekday[t]
        prod = product[ids]
        w = week[min(anchor - 1, cutoff - 1)] - 1
        def avg(prefix, rows, end, span):
            return (prefix[rows, end] - prefix[rows, end - span]) / span
        mean56 = avg(cumulative, ids, anchor, 56)
        nat56 = avg(national_cumulative, prod, anchor, 56)
        share = (mean56 + .02) / (nat56 + .2)
        cols = dict(product=prod, department=dept[ids], weekday=weekday[t], month=month[t],
                    day=dom[t], week_of_month=(dom[t]-1)//7, event=special[t], second_event=special2[t],
                    event_tomorrow=special[t+1] if t+1 < len(special) else -1,
                    event_yesterday=special[t-1], snap=snap[t,state[ids]],
                    price=price[ids,w], price_delta=price[ids,w]-price[ids,w-4])
        for lag in (28, 35, 42, 49, 56):
            cols[f"lag_{lag}"] = local[ids,t-lag]
        for span in (7, 14, 28, 56, 112, 182):
            cols[f"mean_{span}"] = avg(cumulative, ids, anchor, span)
        cols["weekday_4w"] = local[ids,t-28:t:7].mean(1)
        cols["weekday_12w"] = local[ids,t-84:t:7].mean(1)
        cols["weekday_previous_year"] = local[ids,t-378:t-343:7].mean(1)
        for span in (7, 28, 112):
            cols[f"product_{span}"] = avg(national_cumulative,prod,anchor,span)*share
        cols["product_weekday"] = national[prod,t-56:t:7].mean(1)*share
        cols["product_annual"] = national[prod,t-378:t-343:7].mean(1)*share
        cols["sale_probability"] = (local[ids,anchor-28:anchor] > 0).mean(1)
        if moments and anchor>cutoff:
            obs=(local[ids,anchor-28:cutoff]>0).sum(1)
            cols["sale_probability"]=(obs+probability[ids,:anchor-cutoff].sum(1))/28
        return np.column_stack([np.broadcast_to(v, (len(ids),)) for v in cols.values()]).astype("float32"), list(cols)

    rng = np.random.default_rng(settings["seed"])
    dates = [int(rng.integers(a,min(a+settings["stride"],cutoff)))
             for a in range(cutoff-settings["days"],cutoff,settings["stride"])]
    trained = []
    for st in np.unique(store):
        ids = np.flatnonzero(store == st)
        first, names = features(ids, dates[0])
        size = len(ids)
        x = np.empty((size*len(dates), first.shape[1]), dtype="float32")
        x[:size] = first
        for i,t in enumerate(dates[1:],1):
            x[i*size:(i+1)*size] = features(ids,t)[0]
        y = past[np.ix_(ids,dates)].T.reshape(-1)
        training = lgb.Dataset(x,label=y,feature_name=names,
                               categorical_feature=["product","department","weekday","event","second_event",
                                                    "event_tomorrow","event_yesterday"])
        params = dict(PARAMETERS, objective="tweedie", learning_rate=settings["lr"],
                      tweedie_variance_power=settings["power"], num_leaves=settings["leaves"],
                      min_data_in_leaf=65, num_threads=4, seed=settings["seed"])
        model = lgb.train(params,training,num_boost_round=settings["rounds"])
        trained.append((ids,model))
        del training,x

    for anchor in range(cutoff,cutoff+28,7):
        # The prior week's predicted totals are available to every store at this point.
        for ids,model in trained:
            x = np.concatenate([features(ids,t)[0] for t in range(anchor,anchor+7)])
            pred = np.maximum(.00001,model.predict(x,num_threads=4)).reshape(7,len(ids)).T
            if moments:
                phi=empirical[ids,None]
                probability[ids,anchor-cutoff:anchor-cutoff+7]=(1-(1+phi*pred)**(-1/phi)
                                                                if moments=='empirical' else -np.expm1(-pred))
            local[ids,anchor:anchor+7] = pred
        for t in range(anchor,anchor+7):
            national[:,t] = np.bincount(product,weights=local[:,t],minlength=len(national))
            cumulative[:,t+1] = cumulative[:,t] + local[:,t]
            national_cumulative[:,t+1] = national_cumulative[:,t] + national[:,t]
    return local[:,cutoff:].copy()
