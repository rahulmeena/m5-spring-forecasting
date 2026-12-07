"""Improve forecasts within a store–department while preserving its forecast total."""
from hashlib import sha256
import json
import os

import numpy as np
import pandas as pd

from compare import HERE
from improve import reconcile
from overnight_direct import direct_stores


def _sum_matrix(values,ids):
    totals=np.zeros((int(ids.max())+1,values.shape[1]),dtype="float64")
    np.add.at(totals,ids,values)
    return totals


def share_forecast(run,c,cut):
    ctx=run.context(cut)
    source=run.predict(c["source"],cut)
    targets=_sum_matrix(source,ctx.ids)
    other=run.predict(c["challenger"],cut)
    adjusted=reconcile(np.maximum(other,1e-8),ctx.ids,targets,1.)
    mix=c["weight"]
    if c.get("gate")=="sparse":
        freq=np.mean(run.s[:,cut-84:cut]>0,axis=1)
        mix=mix*np.clip((.85-freq)/.65,0,1)[:,None]
    result=(1-mix)*source+mix*adjusted
    # Gated row-specific weights can otherwise move the top-level totals.
    return reconcile(result,ctx.ids,targets,1.)


def product_balance(run,c,cut):
    ctx=run.context(cut)
    source=run.predict(c["source"],cut)
    target_sd=_sum_matrix(source,ctx.ids)
    settings=c["target"]
    region=settings["level"]=="state"
    cols=["state_id","item_id"] if region else ["item_id"]
    index=pd.MultiIndex.from_frame(run.meta[cols])
    ids,unique=pd.factorize(index,sort=True)
    members=run.meta.assign(node=ids).drop_duplicates("node").sort_values("node")
    allocation_cols=["state_id","dept_id"] if region else ["dept_id"]
    allocations=pd.factorize(pd.MultiIndex.from_frame(members[allocation_cols]),sort=True)[0]
    current=_sum_matrix(source,ids)
    if settings["model"]=="original":
        assert not region
        pred=ctx.get("national")
    else:
        tag=sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:16]
        cache=HERE/"overnight"/"cache"/f"product-{tag}-{cut}.npy"
        if cache.exists():
            pred=np.load(cache)
        else:
            known=_sum_matrix(run.s[:,:cut],ids)
            means=_sum_matrix(np.nan_to_num(run.p),ids)
            count=_sum_matrix(np.isfinite(run.p),ids)
            prices=np.divide(means,count,out=np.full_like(means,np.nan),where=count>0)
            if region:
                meta=members.assign(store_id=members.state_id)
                cal=run.cal
            else:
                meta=members.assign(store_id="US",state_id="CA")
                cal=run.cal.copy()
                cal["snap_CA"]=.4*cal.snap_CA+.3*cal.snap_TX+.3*cal.snap_WI
            pred=direct_stores(meta,known,cal,prices,settings["params"])
            tmp=cache.with_suffix(".new.npy")
            np.save(tmp,pred);os.replace(tmp,cache)
    # Match the department (or state–department) totals enforced by the store forecasts.
    pred=reconcile(np.maximum(pred.astype("float64"),1e-9),allocations,_sum_matrix(current,allocations),1.)
    desired=(1-c["weight"])*current+c["weight"]*pred
    fc=source
    for iteration in range(c["passes"]):
        fc=reconcile(fc,ids,desired,1.)
        fc=reconcile(fc,ctx.ids,target_sd,1.)
    return fc
