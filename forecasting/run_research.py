"""Run the bounded search, lock its winner, and generate both M5 forecast blocks."""
import argparse
import hashlib
import shutil
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare import HERE, KEY, CUTOFFS, read_data, score
from research_data import OUT
from research_models import Forecasts

SINGLES = ['ridge','ridge+dept','patch','patch+dept']
DEV = CUTOFFS[:2]
COLS = [f'F{i}' for i in range(1,29)]


def evaluate(cut, data, forecasts):
    m,s,c,p,w=data
    return score(cut,m,s,c,p,w,forecasts)


def run_search(data):
    m,s,c,p,w=data
    original=json.loads((HERE/'comparison/scores.json').read_text())
    old=json.loads((HERE/'improved/scores.json').read_text())
    scores={name:[] for name in ('last_week','four_weekdays','tree','tree+dept',*SINGLES)}
    contexts=[]
    for i,cut in enumerate(DEV):
        context=Forecasts(m,s,c,p,cut)
        contexts.append(context)
        vals={name:context.get(name) for name in ['tree+dept',*SINGLES]}
        result=evaluate(cut,data,vals)
        np.testing.assert_allclose(result['tree+dept']['wrmsse'],old['folds'][i]['scores']['1.0']['wrmsse'],atol=1e-7)
        for name,legacy in [('last_week','last_week'),('four_weekdays','four_weekdays'),('tree','lightgbm')]:
            scores[name].append(original['folds'][i]['scores'][legacy]['wrmsse'])
        for name in result:
            scores[name].append(result[name]['wrmsse'])
        print('Development',cut,{k:round(v['wrmsse'],6) for k,v in result.items()},flush=True)
    # Select a non-tree challenger by its ability to forecast within departments,
    # then test whether combining the two model families improves the incumbent.
    alt=min(('ridge+dept','patch+dept'),key=lambda k:np.mean(scores[k]))
    blend_names=[f'blend:{alt}:{f}' for f in (.25,.5,.75)]
    for name in blend_names:
        scores[name]=[]
    for cut,ctx in zip(DEV,contexts):
        blend=evaluate(cut,data,{name:ctx.get(name) for name in blend_names})
        for k,v in blend.items():
            scores[k].append(v['wrmsse'])
    rows=[]
    best=float('inf')
    for n,(k,v) in enumerate(scores.items(),1):
        mean=float(np.mean(v))
        keep=mean<best
        best=min(best,mean)
        rows.append(dict(trial=n,recipe=k,origin_1857=v[0],origin_1885=v[1],
                         mean_wrmsse=mean,best_so_far=best,decision='keep' if keep else 'discard',
                         source='previously measured' if n<=4 else 'new trial'))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'trials.csv',index=False)
    winner=table.loc[table.mean_wrmsse.idxmin(),'recipe']
    assert winner not in ('last_week','four_weekdays')  # fixed historical incumbents already beat these
    locked=dict(metric='mean WRMSSE on origins 1857 and 1885',winner=winner,
                dev_wrmsse=best, challengers=SINGLES, adaptive_blend_partner=alt,
                blend_weights=[.25,.5,.75], seed=217,
                neural_runs={str(cut):ctx.patch_stats for cut,ctx in zip(DEV,contexts)},
                trial_log_sha256=hashlib.sha256((OUT/'trials.csv').read_bytes()).hexdigest())
    (OUT/'selection.json').write_text(json.dumps(locked,indent=2)+'\n')
    (OUT/'round1').mkdir(exist_ok=True)
    for artifact in ('trials.csv','selection.json'):
        shutil.copyfile(OUT/artifact,OUT/'round1'/artifact)
    print('Selection locked:',winner,best,flush=True)


def write_submission(data):
    locked=json.loads((OUT/'selection.json').read_text())
    assert locked['trial_log_sha256']==hashlib.sha256((OUT/'trials.csv').read_bytes()).hexdigest()
    m,s,cal,p,_=data
    prefix=m.item_id+'_'+m.store_id
    parts=[]
    meta={}
    for cut,suffix in ((1913,'validation'),(1941,'evaluation')):
        ctx=Forecasts(m,s,cal,p,cut)
        pred=ctx.get(locked['winner'])
        assert pred.shape==(30490,28)
        block=pd.DataFrame(pred,columns=COLS,index=pd.Index(prefix+'_'+suffix,name='id'))
        parts.append(block)
        meta[suffix]=dict(cutoff=cut,from_day=cut+1,to_day=cut+28,
                          model_seconds=ctx.times,neural_run=ctx.patch_stats)
        if cut==1913:
            meta[suffix]['wrmsse']=evaluate(cut,data,{'selected':pred})['selected']['wrmsse']
        print('Prepared',suffix,meta[suffix],flush=True)
    template=pd.read_csv(HERE/'data/sample_submission.csv')
    assert template.shape==(60980,29) and list(template.columns)==['id',*COLS]
    assembled=pd.concat(parts)
    assert assembled.index.is_unique and template.id.is_unique and set(assembled.index)==set(template.id)
    assembled.loc[template.id].to_csv(OUT/'submission.csv',float_format='%.10g')
    actual=pd.read_csv(OUT/'submission.csv')
    pd.testing.assert_series_equal(actual.id,template.id)
    assert list(actual.columns)==list(template.columns)
    np.testing.assert_allclose(actual[COLS],assembled.loc[template.id,COLS],rtol=1e-9)
    assert np.isfinite(actual[COLS].to_numpy()).all() and (actual[COLS]>=0).all().all()
    meta.update(recipe=locked['winner'],predictions=60980*28,
                sha256=hashlib.sha256((OUT/'submission.csv').read_bytes()).hexdigest(),
                template_sha256=hashlib.sha256((HERE/'data/sample_submission.csv').read_bytes()).hexdigest())
    (OUT/'submission_check.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['search','submit-file','all'],default='all',nargs='?')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    data=read_data(forecast_days=28)
    if args.stage in ('all','search'):
        run_search(data)
    if args.stage in ('all','submit-file'):
        write_submission(data)
