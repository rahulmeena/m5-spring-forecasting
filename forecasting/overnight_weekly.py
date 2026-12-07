"""Forecast weekly volumes independently of their within-week daily sales pattern."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from overnight_nodes import node_design
from overnight_shares import _sum_matrix


def weekly_nodes(meta,past,calendar,settings):
    daily,keys,shares,groups=node_design(meta,past)
    cutoff=past.shape[1]
    dates=pd.to_datetime(calendar.date)
    offset=cutoff%7
    assert dates.iloc[offset].weekday()==0
    nweek=(cutoff-offset)//7
    sales=daily[:,offset:].reshape(len(keys),nweek,7).sum(2)
    nw=nweek+4
    ix=offset+np.arange(nw)*7
    start=dates.iloc[ix].dt
    nums=calendar[["snap_CA","snap_TX","snap_WI"]].to_numpy()[offset:offset+7*nw]
    snaps=(shares@nums.T).reshape(len(keys),nw,7)
    events=calendar.iloc[offset:offset+7*nw][["event_name_1","event_name_2"]].fillna("").to_numpy().reshape(nw,7,2)
    special=["Easter","Christmas","Mother's day","MemorialDay","Thanksgiving","NewYear","SuperBowl",
             "IndependenceDay","LaborDay","Father's day","Halloween","PresidentsDay","ValentinesDay"]
    cal={}
    for name in special:
        hit=np.any(events==name,axis=(1,2))
        cal[name]=hit
        cal[name+"_next"]=np.r_[hit[1:],False]
    static={k:pd.Categorical(keys[k].fillna("All")).codes[:,None] for k in ["store_id","state_id","dept_id","cat_id"]}
    static["level"]=keys.level.to_numpy()[:,None]
    def build(o):
        week=o+np.arange(4)
        scale=np.maximum(1,sales[:,o-4:o].mean(1,keepdims=True))
        cols=dict(static,week_ahead=np.arange(4),month=start.month.to_numpy()[week],
                  dom=start.day.to_numpy()[week],day_in_year=start.dayofyear.to_numpy()[week],
                  snap=snaps[:,week,:].sum(2),weekend_snap=snaps[:,week,-2:].sum(2),
                  level_log=np.log(scale))
        for k in [1,2,4,8,13,26,52]:
            cols[f"avg_{k}"]=sales[:,o-k:o].mean(1,keepdims=True)/scale
        cols["prior8"]=sales[:,o-12:o-4].mean(1,keepdims=True)/scale
        cols["prior26"]=sales[:,o-39:o-13].mean(1,keepdims=True)/scale
        cols["volatility"]=sales[:,o-8:o].std(1,keepdims=True)/scale
        ratios=[]
        for year in (1,2,3):
            t=o-52*year
            if t<8:
                value=np.full((len(keys),4),np.nan)
                adjacent=value
            else:
                ref=np.maximum(1,sales[:,t-4:t].mean(1,keepdims=True))
                value=sales[:,week-52*year]/ref
                adjacent=sum(sales[:,week-52*year+j] for j in [-2,-1,0,1,2])/(5*ref)
                ratios.append(np.clip(adjacent,.5,1.8))
            cols[f"annual_{year}"]=value
            cols[f"annual_smooth_{year}"]=adjacent
        cols["typical_growth"]=np.mean(ratios,axis=0)
        for label,val in cal.items():cols[label]=val[week]
        X=np.column_stack([np.broadcast_to(v,(len(keys),4)).ravel() for v in cols.values()]).astype("float32")
        return X,list(cols),scale
    xs,ys=[],[]
    for o in range(max(67,nweek-settings["weeks"]),nweek-3):
        features,names,scale=build(o)
        xs.append(features);ys.append((sales[:,o:o+4]/scale).ravel())
    train=lgb.Dataset(np.concatenate(xs),label=np.concatenate(ys),feature_name=names,
                      categorical_feature=list(static))
    params=dict(objective=settings["loss"],num_leaves=settings["leaves"],learning_rate=settings["lr"],
                min_data_in_leaf=90,num_threads=4,deterministic=True,force_col_wise=True,seed=42,verbosity=-1)
    model=lgb.train(params,train,num_boost_round=settings["rounds"])
    future,_,scale=build(nweek)
    pred=np.maximum(.05,model.predict(future,num_threads=4).reshape(len(keys),4))*scale
    return groups,pred


def adjust_weeks(run,c,cut):
    source=run.predict(c["source"],cut)
    rules=c["weekly"]
    cache_key=("weekly",cut,tuple(sorted(rules["params"].items())))
    if cache_key not in run.node_cache:
        run.node_cache[cache_key]=weekly_nodes(run.meta,run.s[:,:cut],run.cal,rules["params"])
        if len(run.node_cache)>60:run.node_cache.pop(next(iter(run.node_cache)))
    groups,target=run.node_cache[cache_key]
    for level in rules["levels"]:
        ids,idx=groups[level]
        summed=_sum_matrix(source,ids).reshape(-1,4,7).sum(2)
        factor=(1-rules["weight"])+rules["weight"]*(target[idx]/np.maximum(1e-9,summed))
        source=source*np.repeat(factor[ids],7,axis=1)
    return source
