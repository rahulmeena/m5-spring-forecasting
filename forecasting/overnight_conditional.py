"""Learn the division of four matching weekdays conditional on their observed historical total."""
import numpy as np
import pandas as pd
from scipy.linalg import solve

from improve import reconcile
from overnight_models import design_calendar
from overnight_shares import _sum_matrix


def calendar_basis(calendar,state,rich):
    x,pen=design_calendar(calendar,state)
    if not rich:return x,pen
    dates=pd.to_datetime(calendar.date)
    dw=dates.dt.dayofweek.to_numpy()
    day=dates.dt.day.to_numpy()
    month=dates.dt.month.to_numpy()
    snap=calendar["snap_"+state].to_numpy(dtype=int)
    if state=="US":
        snap=(calendar.snap_CA+calendar.snap_TX+calendar.snap_WI).to_numpy(dtype=int)
    index=np.arange(len(calendar))
    pieces=[x]; penalties=[pen]
    def term(v,shrink):
        a=pd.get_dummies(pd.Series(v),dtype=float).to_numpy()
        pieces.append(a);penalties.append(np.full(a.shape[1],shrink))
    if state=="US":
        for region in ["CA","TX","WI"]:
            pays=calendar["snap_"+region].to_numpy()
            term(pays*7+dw,10)
            term(np.roll(pays,1)*7+dw,20)
    for offset in (-2,-1,1,2):
        other=snap[np.clip(index+offset,0,len(index)-1)]
        term(dw+7*(snap+2*other),18)
    n3=np.convolve(snap,[1,1,1],mode="full")[:len(snap)]
    term(dw+7*n3,18)
    last_snap=index-np.maximum.accumulate(np.where(snap>0,index,-20))
    term(np.minimum(last_snap,9),12)
    term(np.minimum(last_snap,9)+10*(dw>=5),25)
    # Known calendar positions of month-end and semi-monthly paydays, adjusted to the prior Friday.
    stamps=pd.date_range(dates.min()-pd.Timedelta(days=35),dates.max()+pd.Timedelta(days=35),freq="D")
    pay=stamps[(stamps.day==1)|(stamps.day==15)]
    pay=pay-pd.to_timedelta(np.maximum(0,pay.dayofweek-4),unit="D")
    xday=dates.to_numpy(dtype="datetime64[D]").astype(int)
    pday=np.unique(pay.to_numpy(dtype="datetime64[D]").astype(int))
    ip=np.searchsorted(pday,xday,side="right")
    since=np.minimum(12,xday-pday[np.clip(ip-1,0,len(pday)-1)])
    until=np.minimum(12,pday[np.minimum(ip,len(pday)-1)]-xday)
    term(since,12);term(until,18);term(since+13*(dw>=5),24)
    term((day-1)//7+5*((month-1)//3),28)
    term(np.minimum(dates.dt.days_in_month.to_numpy()-day,7),15)
    for off in (-3,-2,-1,0,1,2,3):
        for name in ("event_type_1","event_type_2"):
            term(calendar[name].shift(off).fillna("ordinary"),16+abs(off)*3)
    angle=dates.dt.dayofyear.to_numpy()*2*np.pi/365.25
    for k in (1,2,3,4):
        season=np.column_stack([np.sin(k*angle),np.cos(k*angle)])
        pieces.extend([season,season*(dw[:,None]>=5)])
        penalties.extend([np.full(2,2*k*k),np.full(2,7*k*k)])
    return np.column_stack(pieces),np.concatenate(penalties)


def learn_profile(run,cut,settings):
    ctx=run.context(cut)
    sales=run.totals[cut]
    return fit_profiles(sales,ctx.groups,run.cal,cut,settings)


def fit_profiles(sales,groups,cal,cut,settings):
    starts=np.arange(cut-28,27,-7)[::-1][::settings["stride"]]
    ix=starts[:,None,None]+np.arange(28).reshape(1,4,7)
    if settings["response"]=="log":
        normalized=np.log(np.maximum(sales,np.maximum(1,sales[:,-365:].mean(1)[:,None])*.015))
    else:
        normalized=sales
    out=np.empty((len(sales),28))
    states=groups.store_id.str[:2].to_numpy()
    for state in np.unique(states):
        group_ids=np.flatnonzero(states==state)
        basis,pen=calendar_basis(cal.iloc[:cut+28],state,settings["rich"])
        training=basis[ix]
        training-=training.mean(1,keepdims=True)
        weight=np.repeat(2**((starts-cut+28)/settings["half_life"]),28)
        train=training.reshape(-1,len(pen))
        wy=normalized[group_ids][:,ix]
        center=wy.mean(2,keepdims=True)
        if settings["response"]=="log":wy=wy-center
        else:wy=np.clip(wy/np.maximum(1,center)-1,-1,3.)
        target=wy.reshape(len(group_ids),-1)
        wx=train.T*weight
        gram=wx@train+np.diag(pen*settings["ridge"]+1.e-5)
        coef=solve(gram,wx@target.T,assume_a="pos",check_finite=False)
        xf=basis[cut:cut+28].reshape(4,7,-1)
        xf=xf-xf.mean(0,keepdims=True)
        offsets=(xf.reshape(28,-1)@coef).T
        for _,sub in groups.iloc[group_ids].groupby("dept_id").indices.items():
            offsets[sub]=(1-settings["pool"])*offsets[sub]+settings["pool"]*offsets[sub].mean(0)
        values=np.exp(np.clip(offsets,-4,2)) if settings["response"]=="log" else np.maximum(.03,1+offsets)
        out[group_ids]=values
    return out


def replace_profile(run,conf,cut):
    src=run.predict(conf["source"],cut)
    ctx=run.context(cut)
    target=_sum_matrix(src,ctx.ids).reshape(-1,4,7)
    key=("matched-weekdays",cut,tuple(sorted(conf["profile"].items())))
    if key not in run.node_cache:
        run.node_cache[key]=learn_profile(run,cut,conf["profile"])
        if len(run.node_cache)>65:run.node_cache.pop(next(iter(run.node_cache)))
    shares=run.node_cache[key].reshape(-1,4,7).copy()
    shares*=target.sum(1,keepdims=True)/shares.sum(1,keepdims=True)
    return reconcile(src,ctx.ids,shares.reshape(-1,28),conf["weight"])
