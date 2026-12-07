"""One-day-ahead tree model rolled forward 28 times using its own prior forecasts."""
from hashlib import sha256
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from compare import HERE, PARAMETERS

def recursive_forecast(meta,past,cal,price,conf):
    cut=past.shape[1];n=len(past)
    work=np.zeros((n,cut+28),dtype='float32');work[:,:cut]=past
    codes={k:pd.Categorical(meta[k]).codes for k in ['item_id','store_id','dept_id','cat_id']}
    item=codes['item_id'];count=int(max(item))+1
    national=np.zeros((count,cut+28),dtype='float32');np.add.at(national,item,work)
    date=pd.to_datetime(cal.date).dt
    weekday=date.dayofweek.to_numpy();month=date.month.to_numpy();dom=date.day.to_numpy()
    ev=pd.Categorical(cal.event_name_1.fillna('none')).codes
    state=meta.state_id.map({'CA':0,'TX':1,'WI':2}).to_numpy()
    snap=cal[['snap_CA','snap_TX','snap_WI']].to_numpy()
    week=cal.week_index.to_numpy()
    moments=conf.get('expected_counts')
    probability=np.zeros((n,28),dtype='float32')
    variance=np.zeros_like(probability)
    if moments=='empirical':
        recent=past[:,-112:]
        mean=recent.mean(1)
        dispersion=np.clip((recent.var(1)-mean)/(mean*mean+.3),.025,4.)
    else:
        dispersion=np.zeros(n)
    def feats(t):
        s=work; g=national; w=week[min(t-1,cut-1)]-1
        cols=dict(codes,weekday=weekday[t],month=month[t],day_of_month=dom[t],event=ev[t],
                  near_event=ev[min(t+1,len(ev)-1)],snap=snap[t,state],price=price[:,w],
                  price_change=price[:,w]-price[:,w-4])
        for lag in (1,2,3,7,14,21,28,35):
            cols[f'lag{lag}']=s[:,t-lag]
        for k in (3,7,14,28,56):
            cols[f'mean{k}']=s[:,t-k:t].mean(1)
        cols['weekday_mean']=s[:,t-56:t:7].mean(1)
        cols['nonzero28']=(s[:,t-28:t]>0).mean(1)
        cols['sd28']=s[:,t-28:t].std(1)
        if moments and t>cut:
            # A positive fractional mean represents a probability of sale and predictive variance.
            known=(s[:,t-28:cut]>0).sum(1)
            cols['nonzero28']=(known+probability[:,:t-cut].sum(1))/28
            cols['sd28']=np.sqrt(cols['sd28']**2+variance[:,:t-cut].sum(1)/28)
        cols['annual_weekday']=s[:,t-378:t-343:7].mean(1)
        national_level=g[:,t-56:t].mean(1)[item]
        share=(cols['mean56']+.05)/(national_level+.5)
        cols['national7']=g[:,t-7:t].mean(1)[item]*share
        cols['national_weekday']=g[:,t-56:t:7].mean(1)[item]*share
        return np.column_stack([np.broadcast_to(x,(n,)) for x in cols.values()]).astype('float32'),list(cols)
    # Forecast paths share the same fitted trees. Cache only training settings in the model key.
    training_settings={k:v for k,v in conf.items() if k not in ("paths","dispersion","expected_counts")}
    digest=sha256(json.dumps(training_settings,sort_keys=True).encode()).hexdigest()[:16]
    models=HERE/"overnight"/"boosters"
    models.mkdir(exist_ok=True)
    path=models/f"recursive-{digest}-{cut}.txt"
    if path.exists():
        model=lgb.Booster(model_file=str(path))
    else:
        rng=np.random.default_rng(conf['seed'])
        selected=[int(rng.integers(a,min(cut,a+conf['stride']))) for a in range(cut-conf['days'],cut,conf['stride'])]
        arr=None
        for i,t in enumerate(selected):
            x,names=feats(t)
            if arr is None:arr=np.empty((len(selected)*n,x.shape[1]),dtype='float32')
            arr[i*n:(i+1)*n]=x
        y=past[:,selected].T.reshape(-1)
        ds=lgb.Dataset(arr,label=y,feature_name=names,categorical_feature=[*codes,'weekday','event','near_event'])
        model=lgb.train(dict(PARAMETERS,objective=conf['loss'],learning_rate=conf['lr'],num_leaves=conf['leaves'],
                             tweedie_variance_power=conf['power'],num_threads=5),ds,num_boost_round=conf['rounds'])
        temporary=path.with_suffix(".new")
        model.save_model(str(temporary))
        os.replace(temporary,path)
        files=sorted(models.glob("*.txt"),key=lambda f:f.stat().st_mtime)
        for old in files[:-120]:
            old.unlink(missing_ok=True)
    paths=conf.get("paths",1)
    draw_dispersion=conf.get("dispersion",0)
    totals=np.zeros((n,28),dtype="float64")
    draws=np.random.default_rng(conf["seed"]+cut)
    for trajectory in range(paths):
        for day in range(cut,cut+28):
            x,_=feats(day)
            mean=np.maximum(.00001,model.predict(x,num_threads=5))
            totals[:,day-cut]+=mean
            if paths==1:
                sample=mean
            elif draw_dispersion==0:
                sample=draws.poisson(mean)
            else:
                shape=1/draw_dispersion
                sample=draws.negative_binomial(shape,shape/(shape+mean))
            if moments:
                probability[:,day-cut]=(1-(1+dispersion*mean)**(-1/dispersion)
                                         if moments=='empirical' else -np.expm1(-mean))
                variance[:,day-cut]=mean+dispersion*mean**2
            work[:,day]=sample
            national[:,day]=np.bincount(item,weights=sample,minlength=count)
    return (totals/paths).astype("float32")
