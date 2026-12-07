"""Candidate forecasting families. All sales-array arguments are cut at the forecast origin."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.ndimage import uniform_filter1d
from scipy.linalg import solve
from compare import Features, PARAMETERS, CATEGORICAL
from improve import GroupFeatures, forecast_groups, PARAMS

def design_calendar(cal,state):
    dates=pd.to_datetime(cal.date)
    wd=dates.dt.dayofweek.to_numpy()
    day=dates.dt.day.to_numpy()
    snap=cal['snap_'+state].to_numpy()
    pieces=[]; penalties=[]
    def term(labels,penalty):
        a=pd.get_dummies(pd.Series(labels),dtype=float).to_numpy()
        pieces.append(a); penalties.extend([penalty]*a.shape[1])
    term(wd,1)
    term(day,12)
    term(snap*7+wd,7)
    term((day-1)//5*7+wd,35)
    term(day+32*(wd>=5),45)
    for shift in (0,1,-1,2,-2):
        for name in ('event_name_1','event_name_2'):
            event=cal[name].shift(shift).fillna('none')
            block=pd.get_dummies(event,dtype=float).drop(columns='none',errors='ignore')
            pieces.append(block.to_numpy()); penalties.extend([1.6+abs(shift)*2]*block.shape[1])
    return np.column_stack(pieces),np.array(penalties)

def calendar_totals(past,groups,cal,conf):
    """Fit holiday and pay-cycle effects after removing local level, then re-estimate the current level."""
    cut=past.shape[1]; y=past.astype(float)
    sm=uniform_filter1d(y,size=conf['smooth'],axis=1,mode='nearest')
    # Robust endpoint estimates use available complete weeks for the trend fit.
    n=conf['smooth']//2
    sm[:,:n]=sm[:,n,None]; sm[:,-n:]=sm[:,-n-1,None]
    ratio=np.clip(y/np.maximum(sm,1),0,4)
    days=np.arange(cut)
    obs_weight=2.**((days-cut+1)/conf['years_decay'])
    season=np.ones((len(groups),cut+28))
    for state in ('CA','TX','WI'):
        cols=np.flatnonzero(groups.store_id.str[:2].to_numpy()==state)
        all_x,pen=design_calendar(cal.iloc[:cut+28],state)
        x=all_x[:cut]
        weighted=x.T*obs_weight
        co=solve(weighted@x+np.diag(pen*conf['shrink']),weighted@(ratio[cols]-1).T,assume_a='pos',check_finite=False)
        season[cols]=np.clip(1+(all_x@co).T,.07,3.9)
    observed=season[:,:cut]
    def level(end,half):
        start=max(0,end-int(6*half))
        w=2**(np.arange(start-end+1,1)/half)
        return (y[:,start:end]@w)/(observed[:,start:end]@w)
    current=level(cut,conf['half'])
    growth=np.clip((current+.1)/(level(cut-28,conf['half'])+.1),.83,1.2)
    annual=np.ones((len(groups),28))
    if conf['annual']:
        annual_base=level(cut-364,conf['half'])
        for h in range(28):
            end=cut-364+h
            old=y[:,end-13:end+15].sum(1)/observed[:,end-13:end+15].sum(1)
            annual[:,h]=np.clip(old/np.maximum(.1,annual_base),.67,1.5)
    horizon=np.arange(1,29)/28
    return current[:,None]*season[:,cut:]*growth[:,None]**(conf['trend']*horizon)*annual**conf['annual']

def boosted_totals(past,groups,cal,conf):
    origin=past.shape[1]
    opts=dict(PARAMS,objective=conf['loss'],learning_rate=conf['lr'],num_leaves=conf['leaves'],
              min_data_in_leaf=conf['minleaf'],num_threads=5)
    _,p=forecast_groups(origin,past,GroupFeatures(groups,cal),origins=min(conf['origins'],1+(origin-392-28)//7),
                        params=opts,rounds=conf['rounds'])
    return p

def enhanced_item_forecast(meta,past,cal,price,conf):
    """Pooled direct model with cross-store item demand, recent selling activity and longer seasonality."""
    cut=past.shape[1];n=len(meta)
    ids=pd.factorize(meta.item_id,sort=True)[0]
    nat=np.zeros((max(ids)+1,cut),dtype='float32');np.add.at(nat,ids,past)
    base=Features(meta,cal,price);r=np.arange(n)
    def make(origin):
        make_base=base.at_origin(past[:,:origin])
        weeks=past[:,origin-84:origin].reshape(n,12,7)
        national=nat[:,origin-84:origin].reshape(len(nat),12,7)
        local=weeks.mean((1,2))
        nat_level=national.mean((1,2))
        share=(local+.05)/(nat_level[ids]+.5)
        days_since=np.argmax(past[:,origin-112:origin][:,::-1]>0,axis=1)
        days_since=np.where(past[:,origin-112:origin].any(axis=1),days_since,112)
        pool_dow=national[:,-4:].mean(1)
        latest=national[:,-2:].mean((1,2))[ids]
        def rows(h):
            h=np.broadcast_to(h,(n,))
            x,names=make_base(h)
            last_year=origin+h-1-364
            prior=np.mean([nat[ids,last_year+j] for j in (-14,-7,0,7,14)],axis=0)
            features=[local,share,days_since,latest,latest*share,pool_dow[ids,(h-1)%7]*share,prior*share]
            return np.column_stack([x,*features]).astype('float32'),names+['local84','share','days_since','nat14','expected14','nat_weekday','nat_year']
        return rows
    xs=[];ys=[]
    origin0=cut-28-7*(conf['origins']-1)
    for origin in range(origin0,cut-27,7):
        generate=make(origin)
        h0=np.random.default_rng(origin+conf['seed']).integers(0,28,n)
        for off in range(conf['samples']):
            h=1+(h0+off*(28//conf['samples']))%28
            x,names=generate(h)
            xs.append(x);ys.append(past[r,origin+h-1])
    training=lgb.Dataset(np.concatenate(xs),label=np.concatenate(ys),feature_name=names,categorical_feature=CATEGORICAL)
    xs.clear();ys.clear()
    model=lgb.train(dict(PARAMETERS,objective=conf['loss'],num_leaves=conf['leaves'],
                         learning_rate=conf['lr'],num_threads=5,tweedie_variance_power=conf['power']),
                    training,num_boost_round=conf['rounds'])
    gen=make(cut)
    fc=np.column_stack([model.predict(gen(h)[0],num_threads=5) for h in range(1,29)])
    return np.maximum(.00001,fc)


def joint_product_forecast(meta,past,calendar,settings):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from compare import HERE
    from research_data import CACHE, bundle

    cut=past.shape[1]
    inputs=CACHE/f"input_{cut}.npz"
    if not inputs.exists():
        inputs=bundle(meta,past,calendar,cut)
    # Holiday names and adjacent event dates are known at the forecast origin.
    names=calendar.iloc[:cut+28][["event_name_1","event_name_2"]].fillna("")
    labels=pd.Categorical(names.iloc[:,0]+" / "+names.iloc[:,1]).codes
    dates=np.arange(len(labels))
    nearby=np.stack([labels[np.clip(dates+offset,0,len(labels)-1)] for offset in (-1,0,1)],axis=-1)
    with TemporaryDirectory(dir=HERE/"overnight") as folder:
        path=Path(folder)
        np.save(path/"events.npy",nearby)
        subprocess.run([os.getenv("M5_TORCH_PYTHON",sys.executable),str(HERE/"overnight_neural.py"),str(inputs),
                        str(path/"events.npy"),str(path/"forecast.npy"),json.dumps(settings)],check=True)
        return np.load(path/"forecast.npy",allow_pickle=False)
