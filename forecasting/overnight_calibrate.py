"""Learn how strongly to use department forecasts using completed historical forecast windows."""
import numpy as np
import pandas as pd


def _sum_by_group(data, ids, size):
    result = np.zeros((size, data.shape[1]), dtype="float64")
    np.add.at(result, ids, data)
    return result


def calibrated_forecast(run, source, cut, rules):
    ctx = run.context(cut)
    ids = ctx.ids
    ng = len(ctx.groups)
    raw = dict(source,reconciliation=0.)
    full = dict(source,reconciliation=1.)
    # Estimate blend weights on predictions made a whole horizon before the current origin.
    num = np.zeros(ng)
    den = np.zeros(ng)
    log_bias = np.zeros(ng)
    count = 0.
    prior = rules["prior"]
    for window in range(1,rules["windows"]+1):
        origin = cut-28*window
        assert origin+28<=cut
        a = _sum_by_group(run.predict(raw,origin),ids,ng)
        b = _sum_by_group(run.predict(full,origin),ids,ng)
        truth = _sum_by_group(run.s[:,origin:origin+28],ids,ng)
        weight = .7**(window-1)
        # Normalize before pooling across large and small departments.
        scale = np.maximum(1.,truth.mean(1,keepdims=True))
        delta = (b-a)/scale
        residual = (truth-a)/scale
        num += weight*(delta*residual).mean(1)
        den += weight*(delta**2).mean(1)
        ref = (1-prior)*a+prior*b
        log_bias += weight*np.log(np.clip((truth.sum(1)+1)/(ref.sum(1)+1),.8,1.25))
        count += weight
    if rules["pool"]=="all":
        num[:] = num.mean()
        den[:] = den.mean()
    elif rules["pool"] in ("state","department"):
        labels = ctx.groups.store_id.str[:2] if rules["pool"]=="state" else ctx.groups.dept_id
        codes = pd.factorize(labels)[0]
        for group in np.unique(codes):
            subset = codes==group
            num[subset] = num[subset].mean()
            den[subset] = den[subset].mean()
    pseudo = rules["penalty"]*np.maximum(den, .0001*count)
    w = np.clip((num+prior*pseudo)/(den+pseudo+1e-10),0,1)
    a = run.predict(raw,cut)
    b = run.predict(full,cut)
    bias = np.clip(np.exp(rules["bias"]*log_bias/count),.92,1.08)
    return ((1-w[ids,None])*a+w[ids,None]*b)*bias[ids,None]
