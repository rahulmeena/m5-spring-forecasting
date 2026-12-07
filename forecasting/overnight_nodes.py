"""Share a direct forecasting model across the nine upper levels of the M5 hierarchy."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from baseline import LEVELS
from improve import reconcile


def node_design(meta, past):
    meta = meta.assign(total="Total")
    codes_by_level = {}
    panels, frames, state_shares = [], [], []
    start = 0
    for level, cols in enumerate(LEVELS[:9], 1):
        codes, names = pd.factorize(pd.MultiIndex.from_frame(meta[cols]),sort=True)
        table = names.to_frame(index=False)
        table.columns = cols
        size = len(table)
        codes_by_level[level] = (codes, slice(start,start+size))
        total = np.zeros((size,past.shape[1]),dtype="float64")
        np.add.at(total,codes,past)
        by_state = np.column_stack([np.bincount(codes,meta.state_id.eq(state),minlength=size)
                                    for state in ("CA","TX","WI")])
        state_shares.append(by_state/by_state.sum(1)[:,None])
        panels.append(total)
        table["level"] = level
        if "store_id" in table:
            table["state_id"] = table.store_id.str[:2]
        if "dept_id" in table:
            table["cat_id"] = table.dept_id.str.rsplit("_",n=1).str[0]
        frames.append(table)
        start += size
    return np.concatenate(panels),pd.concat(frames,ignore_index=True),np.concatenate(state_shares),codes_by_level


def node_forecasts(meta,past,calendar,settings):
    sales,keys,shares,groups = node_design(meta,past)
    dates = pd.to_datetime(calendar.date).dt
    dom,weekday,month = dates.day.to_numpy(),dates.dayofweek.to_numpy(),dates.month.to_numpy()
    doy = dates.dayofyear.to_numpy()
    event1 = pd.Categorical(calendar.event_name_1.fillna("ordinary")).codes
    event2 = pd.Categorical(calendar.event_name_2.fillna("ordinary")).codes
    snap = shares @ calendar[["snap_CA","snap_TX","snap_WI"]].to_numpy().T
    static = {k:pd.Categorical(keys[k].fillna("All")).codes[:,None] for k in ("store_id","state_id","dept_id","cat_id")}
    static["level"] = keys.level.to_numpy()[:,None]
    cutoff = past.shape[1]
    size = len(keys)

    def build(origin):
        day = origin+np.arange(28)
        scale = np.maximum(sales[:,origin-28:origin].mean(1,keepdims=True),.1)
        def window(back,span):
            return sales[:,origin-back-span:origin-back].mean(1,keepdims=True)
        def at_year(offset):
            return sales[:,day-offset]
        x = dict(static,horizon=np.arange(1,29),weekday=weekday[day],month=month[day],dom=dom[day],
                 season_sin=np.sin(2*np.pi*doy[day]/365.25),season_cos=np.cos(2*np.pi*doy[day]/365.25),
                 event=event1[day], second_event=event2[day], yesterday=event1[day-1],
                 tomorrow=event1[np.minimum(day+1,len(event1)-1)], snap=snap[:,day],
                 snap_yesterday=snap[:,day-1],snap_tomorrow=snap[:,np.minimum(day+1,snap.shape[1]-1)],
                 snap_prevweek=snap[:,day-7],scale=np.log1p(scale))
        for n in (7,14,56,84,182):
            x[f"level_{n}"] = window(0,n)/scale
        x["trend"] = window(0,28)/np.maximum(window(28,28),.1)
        for n in (4,8,16,26):
            end = sales[:,origin-7*n:origin].reshape(size,n,7).mean(1)
            x[f"weekday_{n}"] = np.tile(end,(1,4))/scale
        prior = np.maximum(window(364,28),.1)
        x["annual"] = at_year(364)/prior
        x["annual_weekday"] = sum(at_year(364+j) for j in (-14,-7,0,7,14))/(5*prior)
        # The equivalent month-day captures benefit cycles even when weekdays move across years.
        x["annual_monthday"] = at_year(365)/prior
        x["annual_local"] = sum(at_year(364+j) for j in range(-7,8))/(15*prior)
        return np.column_stack([np.broadcast_to(a,(size,28)).ravel() for a in x.values()]).astype("float32"),list(x),scale

    origins = list(range(cutoff-28, max(395,cutoff-28-settings["weeks"]*7),-7))
    origins.reverse()
    xs,ys = [],[]
    for origin in origins:
        matrix,names,scale = build(origin)
        xs.append(matrix)
        ys.append((sales[:,origin:origin+28]/scale).ravel())
    train = lgb.Dataset(np.concatenate(xs),label=np.concatenate(ys),feature_name=names,
                        categorical_feature=[*static,"weekday","event","second_event","tomorrow","yesterday"])
    xs.clear()
    params = dict(objective=settings["loss"],num_threads=4,seed=42,num_leaves=settings["leaves"],
                  min_data_in_leaf=settings["minleaf"],learning_rate=settings["lr"],verbosity=-1,
                  deterministic=True,force_col_wise=True,max_bin=127)
    model = lgb.train(params,train,num_boost_round=settings["rounds"])
    future,_,scale = build(cutoff)
    preds = np.maximum(.005,model.predict(future,num_threads=4).reshape(size,28))*scale
    return groups,preds


def adjust_nodes(base,meta,past,calendar,rules,cache):
    key = (past.shape[1],tuple(sorted(rules["params"].items())))
    if key not in cache:
        cache[key] = node_forecasts(meta,past,calendar,rules["params"])
        if len(cache)>40:
            cache.pop(next(iter(cache)))
    groups,pred = cache[key]
    for level in rules["levels"]:
        codes,idx = groups[level]
        base = reconcile(base,codes,pred[idx],rules["mix"])
    return base
