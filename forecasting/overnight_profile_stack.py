"""Estimate calendar-model blend weights from completed same-season or recent 28-day forecasts."""
from hashlib import sha256
import json
import os

import numpy as np
import pandas as pd

from compare import HERE
from improve import GroupFeatures,forecast_groups,reconcile
from overnight_analog import analog_totals
from overnight_conditional import learn_profile
from overnight_gam import seasonal_gam
from overnight_models import calendar_totals
from overnight_shares import _sum_matrix


def _profile(run,spec,origin):
    signature=sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
    filename=HERE/"overnight"/"cache"/f"profile-{signature}-{origin}.npy"
    if filename.exists():return np.load(filename)
    ctx=run.context(origin)
    y=run.totals[origin]
    name=spec["family"]
    param=spec.get("params",{})
    if name=="department tree":
        n=min(156,1+(origin-28-392)//7)
        _,raw=forecast_groups(origin,y,GroupFeatures(ctx.groups,run.cal),origins=n)
    elif name=="calendar":
        raw=calendar_totals(y,ctx.groups,run.cal,param)
    elif name=="calendar analog":
        raw=analog_totals(y,ctx.groups,run.cal,param)
    elif name=="conditional":
        raw=learn_profile(run,origin,param)
    elif name=="seasonal GAM":
        raw=seasonal_gam(y,ctx.groups,run.cal,param)
    else:raise ValueError(name)
    raw=np.maximum(.00001,raw).reshape(-1,4,7)
    fraction=raw/raw.sum(1,keepdims=True)
    temp=filename.with_suffix(".new.npy")
    np.save(temp,fraction);os.replace(temp,filename)
    return fraction


def profile_stack(run,c,cut):
    ctx=run.context(cut)
    src=run.predict(c["source"],cut)
    units=_sum_matrix(src,ctx.ids).reshape(-1,4,7)
    rules=c["stack"]
    offsets={"recent":[28,56,84,112],"season":[336,364,392],
             "mixed":[28,56,84,112,336,364,392],"two years":[336,364,392,700,728,756]}[rules["period"]]
    num=np.zeros(len(units))
    den=np.zeros(len(units))
    for offset in offsets:
        origin=cut-offset
        assert origin+28<=cut
        a=_profile(run,c["left"],origin)
        b=_profile(run,c["right"],origin)
        truth=run.totals[cut][:,origin:origin+28].reshape(-1,4,7)
        truth=truth/np.maximum(.01,truth.sum(1,keepdims=True))
        diff=(b-a)
        num+=np.mean(diff*(truth-a),axis=(1,2));den+=np.mean(diff**2,axis=(1,2))
    if rules["pool"]!="local":
        if rules["pool"]=="state":codes=pd.factorize(ctx.groups.store_id.str[:2])[0]
        elif rules["pool"]=="department":codes=pd.factorize(ctx.groups.dept_id)[0]
        else:codes=np.zeros(len(den),dtype=int)
        for value in np.unique(codes):
            ids=codes==value
            num[ids]=num[ids].mean();den[ids]=den[ids].mean()
    pseudo=rules["ridge"]*np.maximum(den,.00002*len(offsets))
    beta=np.clip((num+rules["prior"]*pseudo)/(den+pseudo+1.e-10),0,1)[:,None,None]
    shape=(1-beta)*_profile(run,c["left"],cut)+beta*_profile(run,c["right"],cut)
    target=shape*units.sum(1,keepdims=True)
    return reconcile(src,ctx.ids,target.reshape(-1,28),c["weight"])
