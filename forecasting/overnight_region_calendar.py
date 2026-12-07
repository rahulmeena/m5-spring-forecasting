"""Estimate daily calendar effects independently at regional and merchandise hierarchy levels."""
import numpy as np
import pandas as pd

from improve import reconcile
from overnight_models import calendar_totals
from overnight_nodes import node_design
from overnight_shares import _sum_matrix


def regional_shapes(run,c,cut):
    fit=c.get("fit","calendar")
    key=("calendar nodes",cut,fit,tuple(sorted(c["params"].items())))
    if key in run.node_cache:
        groups,profile=run.node_cache[key]
    else:
        if cut not in run.regional_panels:
            run.regional_panels[cut]=node_design(run.meta,run.s[:,:cut])
        y,keys,shares,groups=run.regional_panels[cut]
        state=keys.state_id.fillna("US").to_numpy()
        profile=np.empty((len(y),28))
        # The joint SNAP schedule encodes which of CA, TX and WI pay on a given day.
        # A national category can react differently to each state's benefit calendar.
        if fit=="conditional":
            from overnight_conditional import fit_profiles
            cc=run.cal.copy()
            cc["snap_US"]=cc.snap_CA+2*cc.snap_TX+4*cc.snap_WI
            dept=keys.dept_id.fillna("all").astype(str)+"_"+keys.level.astype(str)
            surrogate=pd.DataFrame({"store_id":state,"dept_id":dept})
            profile=fit_profiles(y,surrogate,cc,cut,c["params"])
        for name in ([] if fit=="conditional" else ["CA","TX","WI","US"]):
            pos=np.flatnonzero(state==name)
            if not len(pos):continue
            cc=run.cal
            if name=="US":
                cc=cc.copy()
                cc["snap_CA"]=cc.snap_CA+2*cc.snap_TX+4*cc.snap_WI
                name="CA"
            proxy=pd.DataFrame({"store_id":[name]*len(pos)})
            profile[pos]=calendar_totals(y[pos],proxy,cc,c["params"])
        if len(run.node_cache)>65:run.node_cache.pop(next(iter(run.node_cache)))
        run.node_cache[key]=groups,profile
    ctx=run.context(cut)
    base=run.predict(c["source"],cut)
    original=_sum_matrix(base,ctx.ids).reshape(-1,4,7)
    curr=base
    for position,level in enumerate(c["levels"]):
        ids,idx=groups[level]
        totals=_sum_matrix(curr,ids).reshape(-1,4,7)
        target=profile[idx].reshape(-1,4,7).copy()
        axis={"week":2,"weekday":1,"month":(1,2)}[c["period"]]
        target*=totals.sum(axis=axis,keepdims=True)/np.maximum(1e-8,target.sum(axis=axis,keepdims=True))
        strength=c["weights"][position] if "weights" in c else c["weight"]
        curr=reconcile(curr,ids,target.reshape(-1,28),strength)
    if c["restore"]:
        result=_sum_matrix(curr,ctx.ids).reshape(-1,4,7)
        axis={"week":2,"weekday":1,"month":(1,2)}[c["period"]]
        ratio=original.sum(axis=axis,keepdims=True)/result.sum(axis=axis,keepdims=True)
        ratio=np.broadcast_to(ratio,result.shape).reshape(-1,28)
        curr=curr*(1-c["restore"]+c["restore"]*ratio[ctx.ids])
    if c.get("total_mix") and fit=="calendar":
        ids,idx=groups[c["levels"][-1]]
        totals=_sum_matrix(curr,ids).sum(1)
        ratio=np.clip(profile[idx].sum(1)/np.maximum(.001,totals),.85,1.15)
        curr=curr*(1-c["total_mix"]+c["total_mix"]*ratio[ids,None])
    return curr


def coherent_calendar_mix(run,c,cut):
    """Borrow spatial composition while preserving selected daily and weekday totals."""
    ctx=run.context(cut)
    source=run.predict(c["source"],cut)
    candidate=run.predict(c["challenger"],cut)
    truth=_sum_matrix(source,ctx.ids).reshape(-1,4,7)
    alternative=_sum_matrix(candidate,ctx.ids).reshape(-1,4,7)
    w=c["weight"]
    if c.get("geometric"):
        plan=np.exp((1-w)*np.log(np.maximum(.0001,truth))+w*np.log(np.maximum(.0001,alternative)))
    else:
        plan=np.maximum(.0001,(1-w)*truth+w*alternative)
    keep=c.get("anchor_weight",1.)
    anchor=keep*truth+(1-keep)*alternative
    units=ctx.groups
    fixed=c["fixed"].split("+")
    constraints=[]
    for name in fixed:
        if name=="total":
            codes=np.zeros(len(units),dtype=int)
        elif name=="store":codes=pd.factorize(units.store_id)[0]
        elif name=="state":codes=pd.factorize(units.store_id.str[:2])[0]
        elif name=="department":codes=pd.factorize(units.dept_id)[0]
        elif name=="category":codes=pd.factorize(units.dept_id.str.rsplit("_",n=1).str[0])[0]
        elif name=="state-department":codes=pd.factorize(units.store_id.str[:2]+"/"+units.dept_id)[0]
        elif name=="state-category":codes=pd.factorize(units.store_id.str[:2]+"/"+units.dept_id.str.rsplit("_",n=1).str[0])[0]
        elif name=="store-category":codes=pd.factorize(units.store_id+"/"+units.dept_id.str.rsplit("_",n=1).str[0])[0]
        else:raise ValueError(name)
        daily=_sum_matrix(anchor.reshape(-1,28),codes).reshape(-1,4,7)
        constraints.append((codes,daily))
    axis={"week":2,"weekday":1,"month":(1,2)}[c["period"]]
    margins=anchor.sum(axis=axis,keepdims=True)
    for iteration in range(9 if len(constraints)==1 else 20):
        plan*=margins/plan.sum(axis=axis,keepdims=True)
        for ids,daily in constraints:
            subtotal=_sum_matrix(plan.reshape(-1,28),ids).reshape(-1,4,7)
            plan*=(daily/subtotal)[ids]
    return reconcile(source,ctx.ids,plan.reshape(-1,28),1.)


def borrow_time_margin(run,c,cut):
    """Transfer just weekday or weekly volume from another forecast while preserving the orthogonal margin."""
    ctx=run.context(cut)
    src=run.predict(c["source"],cut)
    peer=run.predict(c["challenger"],cut)
    meta=run.meta
    names={"total":None,"state":["state_id"],"department":["dept_id"],"store":["store_id"],
           "category":["cat_id"],"store-department":["store_id","dept_id"]}
    cols=names[c["level"]]
    ids=(np.zeros(len(src),dtype=int) if cols is None else pd.factorize(pd.MultiIndex.from_frame(meta[cols]),sort=True)[0])
    a=_sum_matrix(src,ids).reshape(-1,4,7)
    b=_sum_matrix(peer,ids).reshape(-1,4,7)
    grand=a.sum((1,2),keepdims=True)
    if c["margin"]=="volume":
        ratio=b.sum((1,2),keepdims=True)/np.maximum(.001,grand)
        target=a*(1-c["weight"]+c["weight"]*ratio)
        return reconcile(src,ids,target.reshape(-1,28),1.)
    b*=grand/np.maximum(.001,b.sum((1,2),keepdims=True))
    w=c["weight"]
    desired=(1-w)*a+w*b
    week=(a if c["margin"]=="weekday" else desired).sum(axis=2,keepdims=True)
    weekday=(desired if c["margin"]=="weekday" else a).sum(axis=1,keepdims=True)
    plan=a.copy()
    for iteration in range(8):
        plan*=week/plan.sum(2,keepdims=True)
        plan*=weekday/plan.sum(1,keepdims=True)
    return reconcile(src,ids,plan.reshape(-1,28),1.)


def seasonal_volume(run,c,cut):
    """Estimate next-month growth from prior years at the same point in the retail calendar."""
    src=run.predict(c["source"],cut)
    if cut not in run.regional_panels:
        run.regional_panels[cut]=node_design(run.meta,run.s[:,:cut],run.cal)
    values,_,_,groups=run.regional_panels[cut]
    ids,idx=groups[c["level"]]
    history=values[idx]
    cumulative=np.column_stack([np.zeros(len(history)),np.cumsum(history,axis=1)])
    def volume(end):
        return np.maximum(.5,cumulative[:,end]-cumulative[:,end-28])
    current=volume(cut)
    latest=np.clip(np.log(current/volume(cut-28)),-.25,.25)
    logs=[];weights=[]
    for year in range(1,6):
        for move in (-7,0,7):
            stop=cut-364*year+move
            if stop<56 or stop+28>cut:continue
            future=np.log(volume(stop+28)/volume(stop))
            observed=np.log(volume(stop)/volume(stop-28))
            logs.append(np.clip(future-c["momentum"]*observed,-.35,.35))
            weights.append(c["decay"]**(year-1)*(.5 if move else 1.))
    typical=np.average(np.stack(logs),axis=0,weights=weights)
    expected=current*np.exp(typical+c["momentum"]*latest)
    prior=_sum_matrix(src,ids).sum(1)
    ratio=np.clip(expected/np.maximum(.01,prior),.85,1.15)
    return src*(1-c["weight"]+c["weight"]*ratio[ids,None])
