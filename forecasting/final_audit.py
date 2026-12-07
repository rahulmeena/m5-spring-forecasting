"""One retrospective test of the frozen CSV against the original private-window outcomes.

This evaluator does not train models or return information to the search.
"""
import hashlib
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd

from baseline import HERE,KEY,LEVELS


def audit():
    from research_data import OUT
    proof=json.loads((OUT/'submission_check.json').read_text())
    checksum=hashlib.sha256((OUT/'submission.csv').read_bytes()).hexdigest()
    assert checksum==proof['sha256']
    frozen=pd.read_csv(OUT/'submission.csv').set_index('id')
    def unpack(stage,cutoff):
        days=[f'd_{i}' for i in range(1,cutoff+1)]
        with ZipFile(HERE/'data/m5.zip') as archive:
            with archive.open(f'sales_train_{stage}.csv') as f:
                known=pd.read_csv(f,dtype=dict.fromkeys(days,'int16'))
            with archive.open(f'weights_{stage}.csv') as f:
                official=pd.read_csv(f)
            with archive.open(f'sales_test_{stage}.csv') as f:
                actual=pd.read_csv(f).set_index(KEY)
        return grade(frozen,stage,cutoff,known,actual,official,days)
    public=unpack('validation',1913)
    np.testing.assert_allclose(np.mean(list(public.values())),proof['validation']['wrmsse'],atol=3e-7,rtol=0)
    results=unpack('evaluation',1941)
    audit_result=dict(wrmsse=float(np.mean(list(results.values()))),levels=results,
                      origin=1941,target_days=[1942,1969],submission_sha256=checksum,
                      source='archived actuals and published evaluation weights, scored locally after CSV freeze')
    (OUT/'retrospective.json').write_text(json.dumps(audit_result,indent=2)+'\n')
    print('Retrospective final WRMSSE',audit_result['wrmsse'],flush=True)



def grade(frozen,stage,cutoff,known,actual,official,days):
    ids=pd.MultiIndex.from_frame(known[KEY])
    assert actual.index.is_unique and actual.index.difference(ids).empty and len(actual)==len(ids)
    future=[f'd_{i}' for i in range(cutoff+1,cutoff+29)]
    observed=actual.loc[ids,future].to_numpy()
    pred=frozen.loc[known.item_id+'_'+known.store_id+'_'+stage].to_numpy()
    err=pd.DataFrame(pred-observed)
    known['total']='Total'
    results={}
    for level,columns in enumerate(LEVELS,1):
        sums=known.groupby(columns,sort=False)[days].sum()
        summed_errors=err.groupby([known[c] for c in columns],sort=False).sum().reindex(sums.index)
        weights=official[official.Level_id==f'Level{level}'].set_index(
            ['Agg_Level_1','Agg_Level_2'][:len(columns)]).weight.reindex(sums.index)
        assert weights.notna().all() and np.isclose(weights.sum(),1)
        active=weights.to_numpy()>0
        raw=sums.to_numpy()[active]
        scale=[]
        for chunk in np.array_split(raw,max(1,len(raw)//400)):
            first=np.argmax(chunk!=0,axis=1)[:,None]
            delta=np.diff(chunk.astype('float64'),axis=1)
            denom=chunk.shape[1]-1-first[:,0]
            scale.extend(np.where(np.arange(delta.shape[1])>=first,delta**2,0).sum(1)/denom)
        rms=np.sqrt((summed_errors.to_numpy()[active]**2).mean(1)/np.array(scale))
        assert np.isfinite(rms).all()
        results[f'level_{level}']=float(np.dot(weights.to_numpy()[active],rms))
    return results

if __name__=='__main__':
    audit()
