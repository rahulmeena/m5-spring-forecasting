"""Store-specific, direct multi-horizon trees with horizon-aligned weekly lags and rolling statistics."""
import lightgbm as lgb
import numpy as np
import pandas as pd


def _prefix(values):
    output=np.zeros((len(values),values.shape[1]+1),dtype="float32")
    np.cumsum(values,axis=1,out=output[:,1:])
    return output


def direct_stores(meta,past,calendar,price,settings):
    cutoff=past.shape[1]
    rows=len(meta)
    item=pd.factorize(meta.item_id,sort=True)[0]
    store=pd.factorize(meta.store_id,sort=True)[0]
    dep=pd.factorize(meta.dept_id,sort=True)[0]
    state=meta.state_id.map({"CA":0,"TX":1,"WI":2}).to_numpy()
    nat=np.zeros((item.max()+1,cutoff),dtype="float32")
    np.add.at(nat,item,past)
    nat_sum=_prefix(nat)
    ts=pd.to_datetime(calendar.date).dt
    dw=ts.dayofweek.to_numpy()
    assert dw[cutoff]==0
    day=ts.day.to_numpy()
    month=ts.month.to_numpy()
    wk=calendar.week_index.to_numpy()
    snap=calendar[["snap_CA","snap_TX","snap_WI"]].to_numpy()
    event=pd.Categorical(calendar.event_name_1.fillna("none")).codes
    second_event=pd.Categorical(calendar.event_name_2.fillna("none")).codes
    recent_data=max(396,cutoff-settings["days"])
    train_days=np.arange(recent_data,cutoff,settings["stride"])
    # Randomly choose a Monday start in the previous four weeks, as on the real forecast date.
    rng=np.random.default_rng(settings["seed"])
    horizons=rng.integers(0,4,size=len(train_days))
    forecast=np.zeros((rows,28),dtype="float32")

    for sid in np.unique(store):
        ids=np.flatnonzero(store==sid)
        st=state[ids[0]]
        products=item[ids]
        y=past[ids].astype("float32")
        prefix=_prefix(y)
        square=_prefix(y*y)
        nonzero=_prefix(y>0)
        last=np.maximum.accumulate(np.where(y>0,np.arange(cutoff,dtype='int16'),-1),axis=1)
        launched=np.argmax(y>0,axis=1)
        launched[~np.any(y>0,axis=1)]=cutoff
        local_price=price[ids]
        def build(t,block):
            a=t-dw[t]-7*block
            assert 0<a<=cutoff
            w=wk[a-1]-1
            level=(prefix[:,a]-prefix[:,a-84])/84
            national=(nat_sum[products,a]-nat_sum[products,a-84])/84
            share=(level+.05)/(national+.5)
            next_event=event[min(t+1,len(event)-1)]
            cols=dict(product=products,dept=dep[ids],weekday=dw[t],day=day[t],month=month[t],
                      horizon=t-a+1,week_of_month=(day[t]-1)//7,calendar_event=event[t],
                      event2=second_event[t],prev_event=event[t-1],next_event=next_event,
                      snap=snap[t,st],prev_snap=snap[t-1,st],next_snap=snap[min(t+1,len(snap)-1),st],
                      age=np.maximum(0,a-launched),days_since=np.minimum(365,a-1-last[:,a-1]),
                      level=level,national_level=national,store_share=share)
            for k in (7,14,28,56,112,182):
                avg=(prefix[:,a]-prefix[:,a-k])/k
                cols[f"mean_{k}"]=avg
                if k in (7,28,112):
                    var=(square[:,a]-square[:,a-k])/k-avg**2
                    cols[f"std_{k}"]=np.sqrt(np.maximum(0,var))
                    cols[f"sell_freq_{k}"]=(nonzero[:,a]-nonzero[:,a-k])/k
                if k in (7,28,112,182):
                    cols[f"pooled_{k}"]=(nat_sum[products,a]-nat_sum[products,a-k])/k*share
            offset=7*(block+1)
            for back in (0,7,14,21,28):
                cols[f"aligned_lag_{back}"]=y[:,t-offset-back]
            cols["weekday_12"]=y[:,t-offset-77:t-offset+1:7].mean(1)
            cols["national_weekday"]=nat[products,t-offset-77:t-offset+1:7].mean(1)*share
            already=t-364
            cols["national_year"]=nat[products,already-14:already+15:7].mean(1)*share
            cols["local_year"]=y[:,already-14:already+15:7].mean(1)
            current=local_price[:,w]
            cols["last_price"]=current
            cols["price_delta"]=current-local_price[:,w-4]
            history=local_price[:,w-12:w+1]
            observed=np.isfinite(history)
            typical=np.nansum(history,axis=1)/np.maximum(1,observed.sum(1))
            cols["relative_price"]=current/np.maximum(typical,.05)
            return np.column_stack([np.broadcast_to(v,(len(ids),)) for v in cols.values()]).astype("float32"),list(cols),a

        first,names,_=build(train_days[0],int(horizons[0]))
        x=np.empty((len(train_days)*len(ids),len(names)),dtype="float32")
        target=np.empty(len(x),dtype="float32")
        cursor=0
        for i,(t,h) in enumerate(zip(train_days,horizons)):
            block,_,origin=build(t,int(h))
            active=launched<origin
            end=cursor+active.sum()
            x[cursor:end]=block[active]
            target[cursor:end]=y[active,t]
            cursor=end
        train=lgb.Dataset(x[:cursor],label=target[:cursor],feature_name=names,
                          categorical_feature=["product","dept","weekday","calendar_event","event2","prev_event","next_event"])
        params=dict(objective=settings["objective"],tweedie_variance_power=settings["power"],
                    learning_rate=settings["lr"],num_leaves=settings["leaves"],min_data_in_leaf=100,
                    max_bin=127,deterministic=True,seed=settings["seed"],force_col_wise=True,
                    num_threads=5,verbosity=-1)
        model=lgb.train(params,train,num_boost_round=settings["rounds"])
        future=np.concatenate([build(t,(t-cutoff)//7)[0] for t in range(cutoff,cutoff+28)])
        pred=model.predict(future,num_threads=5).reshape(28,len(ids)).T
        forecast[ids]=np.maximum(pred,.00001)
        del train,model,x,target
    return forecast
