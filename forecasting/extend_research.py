"""Second research round. All adaptive decisions use the same two development origins."""
import json
import hashlib
import numpy as np
import pandas as pd

from compare import CUTOFFS, HERE, read_data
from research_data import CACHE,OUT
from research_models import Forecasts, GROUP_VARIANTS, NEURAL
from run_research import evaluate,write_submission


def extend(data, resume=False):
    first=OUT/'round1'
    table=pd.read_csv(first/'trials.csv').to_dict('records')
    previous = pd.read_csv(OUT/"trials.csv").to_dict("records") if resume else []
    initial=json.loads((first/'selection.json').read_text())
    dev=CUTOFFS[:2]
    m,s,c,p,_=data
    contexts=[Forecasts(m,s,c,p,d) for d in dev]
    def trial_batch(names, note):
        recorded = previous[len(table):len(table)+len(names)]
        if len(recorded)==len(names) and [r['recipe'] for r in recorded]==names:
            table.extend(recorded)
            return
        result=[{} for _ in dev]
        for i,(d,ctx) in enumerate(zip(dev,contexts)):
            # Score as a batch to reuse the hierarchical aggregation and scale estimates.
            for offset in range(0,len(names),5):
                batch=names[offset:offset+5]
                result[i].update(evaluate(d,data,{k:ctx.get(k) for k in batch}))
        for name in names:
            vals=[res[name]['wrmsse'] for res in result]
            mean=float(np.mean(vals))
            keep=mean<table[-1]['best_so_far']
            table.append(dict(trial=len(table)+1,recipe=name,origin_1857=vals[0],origin_1885=vals[1],
                              mean_wrmsse=mean,best_so_far=min(table[-1]['best_so_far'],mean),
                              decision='keep' if keep else 'discard',source=note))
            print(len(table),name,round(mean,6),'keep' if keep else 'discard',flush=True)
        pd.DataFrame(table).to_csv(OUT/'trials.csv',index=False)
    # Evaluate these independent modifications before selecting an architecture.
    variants=[name for name in NEURAL if name!='patch']
    trial_batch([n+'+dept' for n in variants],'architecture or training change')
    choice=min((r for r in table if r['recipe'].endswith('+dept') and ':' not in r['recipe']),
               key=lambda r:r['mean_wrmsse'])['recipe']
    base=initial['winner']
    trial_batch([f'mix|{base}|{choice}|{f}' for f in (.35,.65)], 'blend with best challenger')
    allocation=min(table,key=lambda r:r['mean_wrmsse'])['recipe']
    trial_batch([f'adjust~{allocation}~{g}~1.0' for g in GROUP_VARIANTS], 'department forecasting change')
    group=min((r for r in table if r['recipe'].startswith('adjust~')),key=lambda r:r['mean_wrmsse'])['recipe'].split('~')[2]
    trial_batch([f'adjust~{allocation}~{group}~{f}' for f in (.35,.65)],'partial group adjustment')
    grouped=min(table,key=lambda r:r['mean_wrmsse'])['recipe']
    trial_batch([f'country@{grouped}@{w}' for w in (.35,.65,1.0)],
                'cross-store product forecast, restore store-department totals')
    winner=min(table,key=lambda r:r['mean_wrmsse'])
    selection=dict(metric=initial['metric'],winner=winner['recipe'],dev_wrmsse=winner['mean_wrmsse'],
                   round1_winner=base,alternative=choice,allocation=allocation,group=group,
                   trial_log_sha256=hashlib.sha256((OUT/'trials.csv').read_bytes()).hexdigest(),
                   local_runs={f.stem:json.loads(f.read_text()) for f in sorted(CACHE.glob('*.json'))
                               if f.stem.endswith(('1857','1885'))})
    (OUT/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    print('Final selection locked',winner,flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    data=read_data(forecast_days=28)
    extend(data,resume=args.resume)
    write_submission(data)
