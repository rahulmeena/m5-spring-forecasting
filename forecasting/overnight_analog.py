"""Forecast relative to level at historically comparable weekdays, pay cycles and holidays."""
import numpy as np
import pandas as pd


def analog_totals(y,groups,cal,conf):
    cut=y.shape[1]
    day=pd.to_datetime(cal.date)
    dow=day.dt.dayofweek.to_numpy()
    dom=day.dt.day.to_numpy()
    event=(cal.event_name_1.fillna("")+"|"+cal.event_name_2.fillna("")).to_numpy()
    sums=np.column_stack([np.zeros(len(y)),np.cumsum(y,axis=1)])
    last=(sums[:,cut]-sums[:,cut-conf["level"]])/conf["level"]
    previous=(sums[:,cut-28]-sums[:,cut-28-conf["level"]])/conf["level"]
    trend=np.clip((last+.1)/(previous+.1),.83,1.2)
    out=np.empty((len(y),28))
    for state in ["CA","TX","WI"]:
        ids=np.flatnonzero(groups.store_id.str[:2].to_numpy()==state)
        if not len(ids):continue
        snap=cal["snap_"+state].to_numpy()
        for h in range(28):
            t=cut+h
            days=np.arange(conf["level"]+28,cut)
            days=days[dow[days]==dow[t]]
            age=(t-days)/365.25
            nearest=np.maximum(1,np.round(age))
            seasonal=np.exp(-.5*((age-nearest)*365.25/conf["season_band"])**2)*conf["year_decay"]**(nearest-1)
            recent=conf["recent"]*np.exp(-(t-days)/56.)
            w=seasonal+recent
            dist=np.abs(dom[days]-dom[t])
            dist=np.minimum(dist,31-dist)
            w*=.2+.8*np.exp(-.5*(dist/conf["month_band"])**2)
            w*=np.where(snap[days]==snap[t],1.,conf["snap_discount"])
            for shift,match in [(0,.025),(-1,.33),(1,.33)]:
                target=event[min(t+shift,len(event)-1)]
                reference=event[np.clip(days+shift,0,len(event)-1)]
                w*=np.where(target==reference,1.,match)
            begin=days-h
            # Compare each historical observation to the level available at an equally distant origin.
            base=(sums[ids[:,None],begin]-sums[ids[:,None],begin-conf["level"]])/conf["level"]
            relative=np.clip(y[ids[:,None],days]/np.maximum(.1,base),.01,4.)
            out[ids,h]=last[ids]*((relative@w)/max(1e-12,w.sum()))*trend[ids]**(conf["momentum"]*(h+1)/28)
    return out


def daily_allocation(run,c,cut):
    from improve import reconcile
    from overnight_shares import _sum_matrix
    ctx=run.context(cut)
    source=run.predict(c["source"],cut)
    previous=_sum_matrix(source,ctx.ids).reshape(-1,4,7)
    reference=dict(family="adjust blend",base="tree",group=c["calendar"],reconciliation=1.)
    profile=_sum_matrix(run.predict(reference,cut),ctx.ids).reshape(-1,4,7)
    axis={"week":2,"weekday":1,"month":(1,2)}[c["period"]]
    anchor=previous.sum(axis=axis,keepdims=True)
    profile*=anchor/np.maximum(.001,profile.sum(axis=axis,keepdims=True))
    return reconcile(source,ctx.ids,profile.reshape(-1,28),c["weight"])


def time_marginals(run,c,cut):
    """Forecast week, weekday, and event-day effects separately and reconcile the resulting table."""
    from improve import reconcile
    from overnight_shares import _sum_matrix
    ctx=run.context(cut)
    source=run.predict(c["source"],cut)
    base=_sum_matrix(source,ctx.ids).reshape(-1,4,7)
    reference=dict(family="adjust blend",base="tree",group=c["calendar"],reconciliation=1.)
    profile=np.maximum(.001,_sum_matrix(run.predict(reference,cut),ctx.ids).reshape(-1,4,7))
    total=base.sum((1,2),keepdims=True)
    relative=profile*(total/profile.sum((1,2),keepdims=True))
    w=c["margins"]
    week=((1-w["week"])*base+w["week"]*relative).sum(2,keepdims=True)
    weekday=((1-w["weekday"])*base+w["weekday"]*relative).sum(1,keepdims=True)
    if w.get("separate_weekly"):
        provider=run.predict(w["separate_weekly"],cut)
        other=_sum_matrix(provider,ctx.ids).reshape(-1,4,7)
        weekly=other.sum(2,keepdims=True)*total/other.sum((1,2),keepdims=True)
        week=(1-w["external_mix"])*week+w["external_mix"]*weekly
    if w.get("geometric"):
        plan=np.exp((1-w["cell"])*np.log(np.maximum(base,.001))+w["cell"]*np.log(relative))
    else:
        plan=(1-w["cell"])*base+w["cell"]*relative
    for iteration in range(8):
        plan*=week/np.maximum(1e-9,plan.sum(2,keepdims=True))
        plan*=weekday/np.maximum(1e-9,plan.sum(1,keepdims=True))
    if w["total"]:
        plan*=1-w["total"]+w["total"]*profile.sum((1,2),keepdims=True)/total
    return reconcile(source,ctx.ids,plan.reshape(-1,28),1.)
