"""Low-memory retail forecasting challengers and helpers for the fixed comparison."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from compare import HERE, Features, PARAMETERS, CATEGORICAL
import lightgbm as lgb
from improve import PARAMS as GROUP_PARAMS
from improve import GROUP, GroupFeatures, forecast_groups, previous_forecast, reconcile
from research_data import CACHE, bundle


def weekday_ridge(past, meta):
    """Fit a shared linear forecast per department using four-week blocks.

    For a fixed weekday forecast, summing squared errors on its four target days
    has the same minimizer as fitting to their average. This reduces numerical work.
    """
    n, cutoff = past.shape
    item = pd.Categorical(meta.item_id).codes
    dept = pd.Categorical(meta.dept_id).codes
    national = np.zeros((int(item.max())+1,cutoff), dtype="float64")
    np.add.at(national,item,past)
    ng = int(dept.max())+1

    def design(o):
        w = past[:,o-84:o].reshape(n,12,7)
        level = w.mean(axis=(1,2))+.5
        nat = national[:,o-84:o].reshape(-1,12,7)
        nat_level = nat.mean(axis=(1,2))
        national_signal = nat[:,-4:].mean(axis=1)[item] * ((level-.5)/(nat_level[item]+.5))[:,None]
        weekmeans = [w[:,-k:].mean(1) for k in (1,4,8,12)]
        totals = [np.broadcast_to(w[:,-k:].mean(axis=(1,2))[:,None], (n,7)) for k in (1,4,12)]
        x = np.stack([np.ones((n,7)),*weekmeans,*totals,national_signal],axis=-1)
        return x/level[:,None,None],level

    first = cutoff - 28*((cutoff-84)//28)
    gram, cross = np.zeros((ng,9,9)),np.zeros((ng,9))
    for origin in range(first,cutoff,28):
        x, scale = design(origin)
        y = past[:,origin:origin+28].reshape(n,4,7).mean(1)/scale[:,None]
        for d in range(ng):
            xx=x[dept==d].reshape(-1,9)
            yy=y[dept==d].ravel()
            gram[d] += xx.T@xx
            cross[d] += xx.T@yy
    coef=np.stack([np.linalg.solve(g+np.eye(9)*np.trace(g)*1e-5,c) for g,c in zip(gram,cross)])
    x,scale=design(cutoff)
    weekly=np.maximum(.001,scale[:,None]*np.einsum('nwj,nj->nw',x,coef[dept]))
    return np.tile(weekly,(1,4))


NEURAL = ['patch','linear_patch','mlp_patch','gru_patch','patch_wide','patch_slow','patch_seed','patch_tweedie','patch_2pass']
GROUP_VARIANTS = {
    'shallower': (156,350,{'num_leaves':15}),
    'deeper': (156,300,{'num_leaves':63}),
    'longhistory': (None,280,{}),
    'recent': (104,220,{}),
    'l1': (156,240,{'objective':'regression_l1'}),
    'tweedie': (156,260,{'objective':'tweedie','tweedie_variance_power':1.3}),
}

def patch_prediction(meta,sales,cal,cutoff,variant='patch'):
    file=CACHE/f'{variant}_{cutoff}.npy'
    if not file.is_file():
        inputs=bundle(meta,sales,cal,cutoff)
        runtime=os.getenv('M5_TORCH_PYTHON',sys.executable)
        subprocess.run([runtime,str(HERE/'patch_forecaster.py'),str(inputs),str(file),"--variant",variant],check=True)
    stats=json.loads(file.with_suffix('.json').read_text())
    assert stats['cutoff']==cutoff
    return np.load(file, allow_pickle=False).astype('float64'),stats


def national_product_forecast(past, meta, calendar, price):
    """Learn the total daily sales of each product across ten stores."""
    ids, unique = pd.factorize(meta.item_id,sort=True)
    n=len(unique)
    cutoff=past.shape[1]
    totals=np.zeros((n,cutoff),dtype='float32')
    np.add.at(totals,ids,past)
    national_meta=meta.drop_duplicates('item_id').set_index('item_id').reindex(pd.Index(unique,name='item_id')).rename_axis('item_id').reset_index()
    national_meta=national_meta.assign(store_id='national',state_id='CA')
    sums=np.zeros((n,price.shape[1]))
    observed=np.zeros_like(sums)
    np.add.at(sums,ids,np.nan_to_num(price))
    np.add.at(observed,ids,np.isfinite(price))
    avg_price=np.divide(sums,observed,out=np.full_like(sums,np.nan),where=observed>0)
    features=Features(national_meta,calendar,avg_price)
    state_weights=meta.drop_duplicates('store_id').state_id.value_counts(normalize=True)
    features.snap=(calendar[['snap_CA','snap_TX','snap_WI']].to_numpy() @
                   state_weights.reindex(['CA','TX','WI']).to_numpy())[:,None]
    x,y=[],[]
    for origin in range(cutoff-28-7*103,cutoff-27,7):
        make=features.at_origin(totals[:,:origin])
        first=np.random.default_rng(origin).integers(0,28,n)
        for shift in (0,14):
            h=(first+shift)%28+1
            block,names=make(h)
            x.append(block)
            y.append(totals[np.arange(n),origin+h-1])
    dataset=lgb.Dataset(np.concatenate(x),label=np.concatenate(y),feature_name=names,
                        categorical_feature=CATEGORICAL)
    model=lgb.train({**PARAMETERS,'num_leaves':47},dataset,num_boost_round=280)
    make=features.at_origin(totals)
    pred=np.column_stack([model.predict(make(h)[0],num_threads=4) for h in range(1,29)])
    return pred


class Forecasts:
    def __init__(self, meta, sales, calendar, price, cutoff):
        self.meta, self.past, self.calendar = meta, sales[:,:cutoff], calendar
        self.price, self.cutoff = price, cutoff
        self.ids, unique = pd.factorize(pd.MultiIndex.from_frame(meta[GROUP]),sort=True)
        self.groups = unique.to_frame(index=False)
        self.groups.columns = GROUP
        self.values = {}
        self.times = {}
        self.patch_stats = None

    def get(self,name):
        if name in self.values:
            return self.values[name]
        t = time.monotonic()
        if name=='tree':
            p=previous_forecast(self.cutoff,self.meta,self.past,self.calendar,self.price)
        elif name=='ridge':
            p=weekday_ridge(self.past,self.meta)
        elif name in NEURAL:
            p,self.patch_stats=patch_prediction(self.meta,self.past,self.calendar,self.cutoff,name)
        elif name=='department' or name.startswith('group/'):
            totals=np.zeros((len(self.groups),self.cutoff))
            np.add.at(totals,self.ids,self.past)
            kw={}
            if name!='department':
                origins,rounds,params = GROUP_VARIANTS[name.split('/')[1]]
                kw=dict(origins=origins or (1+(self.cutoff-28-392)//7),rounds=rounds,
                        params={**GROUP_PARAMS,**params})
            _,p=forecast_groups(self.cutoff,totals,GroupFeatures(self.groups,self.calendar),**kw)
        elif name.endswith('+dept'):
            raw=self.get(name.removesuffix('+dept'))
            p=reconcile(raw,self.ids,self.get('department'),1.0)
        elif name=='national':
            p=national_product_forecast(self.past,self.meta,self.calendar,self.price)
        elif name.startswith('country@'):
            _,source,weight=name.split('@')
            base=self.get(source)
            item_index=pd.factorize(self.meta.item_id,sort=True)[0]
            country_adjusted=reconcile(base,item_index,self.get('national'),float(weight))
            store_dept_target=np.zeros((len(self.groups),28))
            np.add.at(store_dept_target,self.ids,base)
            p=reconcile(country_adjusted,self.ids,store_dept_target,1.0)
        elif name.startswith('mix|'):
            _,a,b,f=name.split('|')
            p=(1-float(f))*self.get(a)+float(f)*self.get(b)
        elif name.startswith('adjust~'):
            _,raw,group,weight=name.split('~')
            p=reconcile(self.get(raw),self.ids,self.get('group/'+group),float(weight))
        elif name.startswith('blend:'):
            _,alternative,weight=name.split(':')
            w=float(weight)
            p=(1-w)*self.get('tree+dept')+w*self.get(alternative)
        else:
            raise KeyError(name)
        assert np.isfinite(p).all() and (p>=0).all()
        self.values[name]=p
        self.times[name]=round(time.monotonic()-t,3)
        return p
