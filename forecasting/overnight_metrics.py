"""Precompute official M5 hierarchy weights and scaling, then score full 28-day forecasts."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack
from baseline import LEVELS, scaled_errors

class Scorer:
    def __init__(self,meta,values,cutoff,calendar,price):
        past=values[:,:cutoff]
        units=past[:,-28:]
        prices=price[:,calendar.week_index.values[cutoff-28:cutoff]]
        assert np.isfinite(prices[units>0]).all()
        revenue=(units * np.nan_to_num(prices).astype('float64')).sum(1)
        meta=meta.assign(total='Total')
        hierarchy=[]; weighted=[]; self.bounds=[]
        for cols in LEVELS:
            codes,idx=pd.factorize(pd.MultiIndex.from_frame(meta[cols]),sort=True)
            group=csr_matrix((np.ones(len(meta)),(codes,np.arange(len(meta)))),shape=(len(idx),len(meta)))
            w=group@revenue
            invscale=np.zeros(len(w))
            for start in range(0,len(w),400):
                sub=group[start:start+400]
                active=w[start:start+400]>0
                if active.any():
                    subhistory=sub[active]@past
                    invscale[start:start+400][active]=scaled_errors(subhistory,np.ones((len(subhistory),1)))
            weighted.append(w/w.sum()*invscale/12)
            hierarchy.append(group)
            self.bounds.append(len(w))
        self.group=vstack(hierarchy,format='csr')
        self.weights=np.concatenate(weighted)
        self.actual=self.group @ values[:,cutoff:cutoff+28].astype('float64')
    def __call__(self,fc):
        if fc.shape!=(30490,28) or not np.isfinite(fc).all() or (fc<0).any():
            raise ValueError('Invalid forecast')
        err=self.group @ fc-self.actual
        by_series=np.sqrt(np.mean(err**2,axis=1))*self.weights
        return float(by_series.sum())
