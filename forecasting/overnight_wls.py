"""Combine competing aggregate forecasts by weighted least-squares reconciliation."""
import numpy as np
from scipy.linalg import solve
from improve import reconcile
from overnight_nodes import node_design,node_forecasts
from overnight_shares import _sum_matrix


def weighted_hierarchy(run,c,cut):
    rule=c["wls"]
    ctx=run.context(cut)
    source=run.predict(c["source"],cut)
    anchor=_sum_matrix(source,ctx.ids)
    info_key=("wls info",cut)
    if info_key not in run.node_cache:
        data,keys,_,groups=node_design(run.meta,run.s[:,:cut])
        matrix=np.zeros((len(keys),len(ctx.groups)))
        unit=run.s[:,cut-28:cut]
        recent_prices=run.p[:,run.cal.week_index.to_numpy()[cut-28:cut]]
        revenue=(unit*np.nan_to_num(recent_prices)).sum(1)
        weight=np.zeros(len(keys))
        for level,(ids,idx) in groups.items():
            matrix[ids+idx.start,ctx.ids]=1.
            value=np.bincount(ids,weights=revenue,minlength=idx.stop-idx.start)
            weight[idx]=value/value.sum()
        risk=np.maximum(1.,np.mean(np.diff(data[:,-365:],axis=1)**2,axis=1))
        run.node_cache[info_key]=matrix,weight,risk,groups
    matrix,weight,risk,groups=run.node_cache[info_key]
    pred_key=(cut,tuple(sorted(rule["params"].items())))
    if pred_key not in run.node_cache:
        run.node_cache[pred_key]=node_forecasts(run.meta,run.s[:,:cut],run.cal,rule["params"])
    _,other=run.node_cache[pred_key]
    if len(run.node_cache)>65:run.node_cache.pop(next(iter(run.node_cache)))
    currently=matrix@anchor
    # The chosen levels supply independent estimates. Penalize large changes to store–departments.
    mask=np.zeros(len(weight))
    for level in rule["levels"]:
        _,idx=groups[level]
        mask[idx]=1
    nodes=mask*weight/risk
    _,idx=groups[9]
    # Group indices are ordered lexicographically in both representations, but use the matrix to align.
    anchor_weight=matrix[idx].T@(weight[idx]/risk[idx])
    gram=matrix.T@(nodes[:,None]*matrix)+np.diag(rule["penalty"]*anchor_weight+1e-12)
    rhs=matrix.T@(nodes[:,None]*(other-currently))
    delta=solve(gram,rhs,assume_a="pos",check_finite=False)
    target=np.maximum(.005,anchor+rule["mix"]*delta)
    return reconcile(source,ctx.ids,target,1.)
