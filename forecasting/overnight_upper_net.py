"""Build causal node windows, train on Apple Silicon and reconcile the forecast."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from compare import HERE
from improve import reconcile
from overnight_nodes import node_design
from overnight_shares import _sum_matrix


def prepare(meta,past,cal,price):
    y,keys,shares,groups=node_design(meta,past)
    nodes,cut=y.shape
    dates=pd.to_datetime(cal.date)
    dow=dates.dt.dayofweek.to_numpy();dom=dates.dt.day.to_numpy();year=dates.dt.dayofyear.to_numpy()
    events=pd.Categorical(cal.event_name_1.fillna("")+"|"+cal.event_name_2.fillna("")).codes
    snap=shares@cal[["snap_CA","snap_TX","snap_WI"]].to_numpy().T
    sd,sd_slice=groups[9]
    rev=np.zeros((sd.max()+1,cut))
    for start in range(0,cut,28):
        end=min(cut,start+28)
        weekly=price[:,cal.week_index.to_numpy()[start:end]]
        rev[:,start:end]=_sum_matrix(past[:,start:end]*np.nan_to_num(weekly),sd)
    map_sd=np.zeros((nodes,len(rev)))
    for codes,idx in groups.values():map_sd[codes+idx.start,sd]=1.
    revenue=map_sd@rev
    first=(y!=0).argmax(1)
    diffsq=np.column_stack([np.zeros(nodes),np.cumsum(np.where(np.arange(cut-1)[None,:]>=first[:,None],
                                                              np.diff(y,axis=1)**2,0),axis=1)])
    containers={k:[] for k in ["h","c","e","n","y","s","w"]}
    origins=list(reversed(range(cut-28,391,-7)))+[cut]
    for o in origins:
        d=o+np.arange(28)
        scale=np.maximum(1,y[:,o-28:o].mean(1,keepdims=True))
        history=y[:,o-84:o]/scale
        def annual(offset):
            t=o-offset
            if t<28:return np.ones((nodes,28))
            reference=np.maximum(1,y[:,t-28:t].mean(1,keepdims=True))
            return sum(y[:,d-offset+j] for j in (-7,0,7))/(3*reference)
        w4=np.tile(history[:,-28:].reshape(nodes,4,7).mean(1),(1,4))
        w12=np.tile(history.reshape(nodes,12,7).mean(1),(1,4))
        daily=[np.sin(2*np.pi*dow[d]/7),np.cos(2*np.pi*dow[d]/7),np.sin(2*np.pi*year[d]/365.25),
               np.cos(2*np.pi*year[d]/365.25),dom[d]/31,snap[:,d],snap[:,d-1],np.arange(28)/27,
               w4,w12,annual(364),annual(728),history[:,-7:].mean(1,keepdims=True),
               np.broadcast_to(np.log1p(scale)/10,(nodes,28)),np.tile(history[:,-7:],(1,4))]
        x=np.stack([np.broadcast_to(a,(nodes,28)) for a in daily],axis=-1)
        e=np.stack([events[np.clip(d+offset,0,len(events)-1)] for offset in (-1,0,1)],axis=-1)
        turnover=revenue[:,o-28:o].sum(1)
        weights=np.empty(nodes)
        for _,idx in groups.values():weights[idx]=turnover[idx]/max(1,turnover[idx].sum())*nodes/9
        sigma=np.sqrt(diffsq[:,o-1]/np.maximum(1,o-first-1))/scale[:,0]
        target=y[:,o:o+28]/scale if o<cut else np.zeros((nodes,28))
        pieces=dict(h=history,c=x,e=np.broadcast_to(e,(nodes,28,3)),n=np.arange(nodes),
                    y=target,w=weights,s=np.clip(sigma,.025,2.))
        for k,v in pieces.items():containers[k].append(v.astype("int16" if k in ["e","n"] else "float32"))
    result={k:np.concatenate(v) for k,v in containers.items()}
    result.update(future_scale=scale.astype("float32"),count=nodes)
    return result,groups


def reconcile_upper_net(run,conf,cut):
    cfg=conf["net"]
    prefix=sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:16]
    cache=HERE/"overnight"/"cache"/f"upper-net-{prefix}-{cut}.npy"
    source=run.predict(conf["source"],cut)
    label=("upper-net keys",cut)
    if not cache.exists():
        data,groups=prepare(run.meta,run.s[:,:cut],run.cal,run.p)
        run.node_cache[label]=groups
        with TemporaryDirectory(dir=HERE/"overnight") as tmp:
            f=Path(tmp);np.savez(f/"input.npz",**data)
            subprocess.run([os.getenv("M5_TORCH_PYTHON",sys.executable),str(HERE/"overnight_node_net.py"),
                            str(f/"input.npz"),str(f/"pred.npy"),json.dumps(cfg)],check=True)
            os.replace(f/"pred.npy",cache)
    if label not in run.node_cache:
        run.node_cache[label]=node_design(run.meta,run.s[:,:cut])[3]
    pred=np.load(cache)
    for level in conf["levels"]:
        codes,idx=run.node_cache[label][level]
        target=pred[idx].astype("float64").reshape(-1,4,7)
        current=_sum_matrix(source,codes).reshape(-1,4,7)
        axes={"week":2,"weekday":1,"month":(1,2),"daily":None}[conf["shape"]]
        if axes is not None:
            target*=current.sum(axes,keepdims=True)/np.maximum(.0001,target.sum(axes,keepdims=True))
        source=reconcile(source,codes,target.reshape(-1,28),conf["weight"])
    return source
