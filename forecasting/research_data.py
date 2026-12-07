"""Construct a model input bundle containing only sales known at one forecast origin."""
from pathlib import Path
import numpy as np
import pandas as pd
from compare import HERE, read_data

CACHE = HERE/'data'/'research'
OUT = HERE/'research'

def bundle(meta, sales, cal, cutoff):
    CACHE.mkdir(exist_ok=True)
    file=CACHE/f'input_{cutoff}.npz'
    dates=pd.to_datetime(cal.date.iloc[:cutoff+28])
    weekday=dates.dt.dayofweek
    angle=2*np.pi*dates.dt.dayofyear/365.25
    common=[np.sin(weekday*2*np.pi/7),np.cos(weekday*2*np.pi/7),np.sin(angle),
            np.cos(angle),dates.dt.day/31,cal.event_name_1.iloc[:len(dates)].notna(),
            cal.event_name_2.iloc[:len(dates)].notna()]
    cc=np.stack([np.column_stack(common+[cal['snap_'+s].iloc[:len(dates)]]) for s in ['CA','TX','WI']])
    np.savez(file,past=sales[:,:cutoff],calendar=cc.astype('float32'),
             item=pd.Categorical(meta.item_id).codes,store=pd.Categorical(meta.store_id).codes,
             state=meta.state_id.map({'CA':0,'TX':1,'WI':2}).to_numpy())
    return file

if __name__=='__main__':
    m,s,c,_,_=read_data(forecast_days=28)
    for cut in (1857,1885):
        bundle(m,s,c,cut)
