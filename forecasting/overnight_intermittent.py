"""TSB and weekly exponential smoothing for intermittent retail unit sales."""
import numpy as np
import pandas as pd


def intermittent_item(meta,past,settings):
    history=past[:,-min(730,past.shape[1]):]
    first=history[:,:28]
    p=(np.count_nonzero(first,axis=1)+.5)/29.
    size=(first.sum(1)+1.)/(np.count_nonzero(first,axis=1)+1.)
    if settings["method"]=="tsb":
        for day in history[:,28:].T:
            sale=day>0
            p+=settings["occurrence"]*(sale-p)
            size+=settings["size"]*sale*(day-size)
        level=p*size
    else:
        weeks=history[:,-7*(history.shape[1]//7):].reshape(len(history),-1,7).mean(2)
        level=weeks[:,:4].mean(1)
        for week in weeks[:,4:].T:
            level+=settings["occurrence"]*(week-level)
    days=7*settings["season_weeks"]
    dow=past[:,-days:].reshape(len(history),-1,7).sum(1).astype(float)
    product=pd.factorize(meta.item_id,sort=True)[0]
    national=np.zeros((max(product)+1,7))
    np.add.at(national,product,dow)
    # Each local series borrows its product's normalized weekday distribution.
    nat=(national+1)/(national.sum(1,keepdims=True)+7)
    pseudo=settings["prior_units"]
    shape=(dow+pseudo*nat[product])/(dow.sum(1,keepdims=True)+pseudo)
    return np.maximum(.00001,np.tile(7*level[:,None]*shape,(1,4)))


def adjust_intermittent(run,c,cutoff):
    from improve import reconcile
    source=run.predict(c["source"],cutoff)
    known=run.s[:,:cutoff]
    candidate=intermittent_item(run.meta,known,c["method"])
    frequency=np.mean(known[:,-84:]>0,axis=1)
    w=c["weight"]
    if c["gate"]=="sparse":
        w=w*np.clip((.85-frequency)/.65,0,1)[:,None]
    elif c["gate"]=="dense":
        w=w*np.clip((frequency-.15)/.7,0,1)[:,None]
    base=(1-w)*source+w*candidate
    ctx=run.context(cutoff)
    target=np.zeros((len(ctx.groups),28));np.add.at(target,ctx.ids,source)
    return reconcile(base,ctx.ids,target,c["preserve"])
