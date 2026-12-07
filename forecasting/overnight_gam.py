"""Penalized additive sales curves with yearly seasonality and a damped local trend."""
import numpy as np
import pandas as pd
from scipy.linalg import solve

from overnight_models import design_calendar


def seasonal_gam(past,groups,calendar,settings):
    cutoff=past.shape[1]
    xday=np.arange(cutoff+28)
    last=cutoff-1
    knots=np.r_[np.arange(0,last,settings["knot_days"]),last]
    # Avoid a very short final interval with a disproportionately uncertain slope.
    if len(knots)>2 and knots[-1]-knots[-2]<settings["knot_days"]/2:
        knots=np.delete(knots,-2)
    interval=np.clip(np.searchsorted(knots,xday,side="right")-1,0,len(knots)-2)
    fraction=(xday-knots[interval])/(knots[interval+1]-knots[interval])
    future=xday>last
    fraction[future]=1+settings["damping"]*(fraction[future]-1)
    trend=np.zeros((len(xday),len(knots)))
    trend[xday,interval]=1-fraction
    trend[xday,interval+1]=fraction
    dates=pd.to_datetime(calendar.date.iloc[:cutoff+28])
    year=dates.dt.dayofyear.to_numpy()/365.25
    weekend=(dates.dt.dayofweek.to_numpy()>=5).astype(float)
    seas=[]
    penalties=[]
    for k in range(1,settings["harmonics"]+1):
        for term in (np.sin(2*np.pi*k*year),np.cos(2*np.pi*k*year)):
            seas.append(term);penalties.append(2*k*k)
            if k<=2:
                seas.append(term*weekend);penalties.append(8*k*k)
    yearly=np.column_stack(seas)
    obs=2**((np.arange(cutoff)-cutoff+1)/settings["half_life"])
    second=np.diff(np.eye(len(knots)),n=2,axis=0)
    forecast=np.empty((len(groups),28))
    for state in ["CA","TX","WI"]:
        ids=np.flatnonzero(groups.store_id.str[:2].to_numpy()==state)
        if not len(ids):continue
        cal,calpen=design_calendar(calendar.iloc[:cutoff+28],state)
        x=np.column_stack([trend,yearly,cal]);train=x[:cutoff]
        wx=train.T*obs
        reg=np.diag(np.r_[np.full(len(knots),.02),penalties,calpen*settings["ridge"]])
        reg[:len(knots),:len(knots)]+=settings["smooth"]*(second.T@second)
        y=past[ids].astype(float)
        median=np.maximum(1,np.median(y[:,-365:],axis=1))
        relative=np.log(np.maximum(y/median[:,None],.01))
        coef=solve(wx@train+reg,wx@relative.T,assume_a="pos",check_finite=False)
        fitted=np.exp(np.clip(x@coef,-5,3)).T*median[:,None]
        # Correct the log-to-mean transform and recent local level using only observed days.
        span=settings["local"]
        weight=2**(np.arange(-span+1,1)/max(7,span/3))
        corr=(y[:,-span:]@weight)/(np.maximum(.01,fitted[:,cutoff-span:cutoff]@weight))
        forecast[ids]=fitted[:,cutoff:]*np.clip(corr,.82,1.22)[:,None]
    return forecast
