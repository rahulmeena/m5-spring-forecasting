"""Search until a fixed deadline. Public scores drive selection; final-window outcomes are excluded."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from compare import HERE,CUTOFFS,KEY,read_data
from research_models import Forecasts
from improve import reconcile
from overnight_metrics import Scorer
from overnight_models import calendar_totals,boosted_totals,enhanced_item_forecast

OUT=HERE/'overnight'
IST=ZoneInfo('Asia/Kolkata')
REF=.5671840210908324
HISTORICAL_TARGET=.42714
DATES=('early','middle','public')
ROOT='blend:patch+dept:0.75'
COLS=[f'F{i}' for i in range(1,29)]
FAMILIES=['calendar','boost','enhanced','recursive','combine']
CAL=dict(smooth=57,years_decay=840,shrink=1,half=35,annual=.35,trend=0.)
GB=dict(loss='regression',lr=.04,leaves=23,minleaf=110,origins=220,rounds=300)
ITEM=dict(loss='tweedie',lr=.06,leaves=63,origins=78,samples=1,seed=91,rounds=300,power=1.25)
REC=dict(loss='tweedie',lr=.055,leaves=63,days=420,stride=4,rounds=330,power=1.15,seed=91)

def now():
    return datetime.now(IST).isoformat(timespec='seconds')
def atomic(path,text):
    temp=path.with_name('.'+path.name+'.new');temp.write_text(text);os.replace(temp,path)
def js(path,obj):
    atomic(path,json.dumps(obj,indent=2)+'\n')
def readj(file,default):
    return json.loads(file.read_text()) if file.exists() else default
def sig(c):
    return hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()[:16]
def log(path,obj):
    with path.open('a') as f:
        f.write(json.dumps(obj)+'\n');f.flush();os.fsync(f.fileno())
def records():
    return [json.loads(s) for s in (OUT/'trials.jsonl').read_text().splitlines() if s] if (OUT/'trials.jsonl').exists() else []

def charts(rows):
    x=np.arange(1,len(rows)+1); public=np.array([r['public'] for r in rows])
    dev=np.array([r['dev_mean'] for r in rows]); best=np.minimum.accumulate(public)
    kept=np.r_[True,np.diff(best)<0]
    many=len(rows)>=60
    if many:
        fig=plt.figure(figsize=(14,7.1),layout='constrained')
        grid=fig.add_gridspec(2,2,width_ratios=[3.9,1.25],height_ratios=[4.8,1.0])
        ax=fig.add_subplot(grid[0,0])
        overview=fig.add_subplot(grid[1,0],sharex=ax)
        milestones=fig.add_subplot(grid[:,1])
        overview.scatter(x,public,c='#9fadb1',s=5)
        overview.scatter(x,dev,c='#497cad',s=4,alpha=.55)
        overview.step(x,best,where='post',color='#21905c',lw=1.25)
        overview.axhline(HISTORICAL_TARGET,color='#90659e',lw=1.2,ls=':',label='May 31 public leader (reported) · 0.42714')
        overview.legend(loc='upper right',frameon=True,fontsize=7)
        overview.set_ylabel('Full range',fontsize=9)
        overview.set_xlabel('Completed trial')
        overview.yaxis.set_major_locator(MaxNLocator(nbins=3))
        overview.spines[['top','right']].set_visible(False)
        overview.grid(axis='y',alpha=.15)
        overview.tick_params(labelsize=8)
        ax.tick_params(axis='x',labelbottom=False)
        values=np.r_[public,dev]
        ax.set_ylim(min(values)-.008,max(REF+.018,np.quantile(values,.91))+.003)
        milestones.set_axis_off()
    else:
        fig,ax=plt.subplots(figsize=(12,5.7))
    ax.scatter(x[~kept],public[~kept],c='#bac4c9',s=22,label='Other public trials',zorder=3)
    ax.step(x,best,where='post',color='#32a66b',lw=2,label='Best public so far')
    ax.scatter(x[kept],public[kept],c='#128044',s=38,label='New public best',zorder=4)
    ax.scatter(x,dev,c='#497cad',s=12,alpha=.54,label='Earlier two-window mean')
    ax.axhline(REF,color='#9e7138',ls='--',lw=1,label='Previous LightGBM (0.56718)')
    # Keep the graph readable when a challenger is far worse than the pack.
    order=np.flatnonzero(kept)
    if len(order)<=7:display=order
    else:
        biggest=np.argsort(np.diff(public[order]))[:5]+1
        display=order[np.unique(np.r_[0,biggest,len(order)-1])]
    names={'combine':'Item / department blend','previous LightGBM':'Previous LightGBM','round-one blend':'Prior transformer blend',
           'seasonal volume':'Historical 28-day growth','temporal transfer':'Forecast volume transfer','calendar composition':'Fixed daily totals','regional calendar':'Regional weekday profiles','historical profiles':'Blend from prior calendars','matched weekdays':'Matched-weekday calendar fit','upper network':'Hierarchy-weighted neural model','time margins':'Week and weekday reconciliation','daily allocation':'Calendar-day allocation','calendar analog':'Comparable historical weekdays','weighted hierarchy':'Least-squares reconciliation','weekly volumes':'Weekly volume model','item shares':'Within-department item shares','product totals':'Product-level reconciliation','seasonal GAM':'Additive season and trend','direct stores':'Direct store-level trees','intermittent demand':'Intermittent-demand smoothing','historical calibration':'Prior-window calibration','expected count features':'Expected sale probabilities','adjust blend':'Blend-weight adjustment','hierarchical network':'Hierarchy-aware neural loss','item blend weights':'Item blend weights','product network':'Joint product network','recursive':'Recursive trees','stores':'Store-specific trees','calendar':'Holiday / SNAP model',
           'boost':'Department trees','enhanced':'Cross-store features','partial reconciliation':'Partial department adjustment',
           'upper hierarchy':'Regional calendar adjustment','pooled hierarchy':'Pooled hierarchy model',
           'forecast blend':'Blend of forecasts','dev-fit blend':'Blend fitted on earlier folds','simulated demand':'Simulated demand paths'}
    if many:
        milestones.text(.02,.92,'Selected improvements',weight='bold',fontsize=11,transform=milestones.transAxes)
    for j,i in enumerate(display):
        label=names.get(rows[i]['family'],rows[i]['family'])
        if rows[i]['family']=='adjust blend' and 'item' in rows[i]['config']:
            cfg=rows[i]['config']
            label=f"{cfg['item']['mix']:.0%} item mix · {cfg.get('reconciliation',1):.0%} department"
        if many:
            y=.82-j*.113
            milestones.text(.02,y,f'Trial {x[i]}  ·  {public[i]:.5f}',color='#087547',fontsize=10,
                            weight='bold',transform=milestones.transAxes)
            milestones.text(.02,y-.043,label,fontsize=9,transform=milestones.transAxes)
        else:
            ax.annotate(label,(x[i],public[i]),xytext=(2,6+8*(i%2)),textcoords='offset points',
                        rotation=22,fontsize=8,color='#087547',ha='right' if i==len(rows)-1 and i>3 else 'left')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10,integer=True))
    if not many:ax.set_xlabel('Completed trial')
    ax.set_ylabel('WRMSSE (lower is better)')
    ax.grid(alpha=.16);ax.spines[['top','right']].set_visible(False);ax.set_xlim(.6,max(7,len(rows)+1))
    ax.set_title(f'M5 local autoresearch  |  {len(rows)} measured  ·  {kept.sum()-1} improvements  ·  best public {best[-1]:.5f}',loc='left',pad=15)
    ax.legend(loc='best',fontsize=8,ncol=2)
    if not many:fig.tight_layout()
    for ext in ('png','pdf'):
        temp=OUT/('progress.new.'+ext);fig.savefig(temp,dpi=140);os.replace(temp,OUT/('progress.'+ext))
    plt.close(fig)

def save_table(rows):
    cols=['trial','family','public','dev_mean','early','middle','best_public','finished','seconds','key']
    atomic(OUT/'trials.csv',pd.DataFrame(rows)[cols].to_csv(index=False))
    charts(rows)

class Run:
    def __init__(self):
        self.meta,self.s,self.cal,self.p,self.weights=read_data(28)
        self.ctx={};self.metrics={};self.totals={};self.hierarchy_cache={};self.node_cache={};self.regional_panels={}
    def context(self,d):
        if d not in self.ctx:
            ctx=Forecasts(self.meta,self.s,self.cal,self.p,d)
            t=np.zeros((len(ctx.groups),d));np.add.at(t,ctx.ids,self.s[:,:d])
            self.totals[d]=t;self.ctx[d]=ctx
        return self.ctx[d]
    def metric(self,d):
        if d not in self.metrics:self.metrics[d]=Scorer(self.meta,self.s,d,self.cal,self.p)
        return self.metrics[d]
    def predict(self,c,d):
        ctx=self.context(d); fam=c['family']
        if fam=='seasonal volume':
            from overnight_region_calendar import seasonal_volume
            return seasonal_volume(self,c,d)
        if fam=='temporal transfer':
            from overnight_region_calendar import borrow_time_margin
            return borrow_time_margin(self,c,d)
        if fam=='calendar composition':
            from overnight_region_calendar import coherent_calendar_mix
            return coherent_calendar_mix(self,c,d)
        if fam=='regional calendar':
            from overnight_region_calendar import regional_shapes
            return regional_shapes(self,c,d)
        if fam=='historical profiles':
            from overnight_profile_stack import profile_stack
            return profile_stack(self,c,d)
        if fam=='matched weekdays':
            from overnight_conditional import replace_profile
            return replace_profile(self,c,d)
        if fam=='upper network':
            from overnight_upper_net import reconcile_upper_net
            return reconcile_upper_net(self,c,d)
        if fam=='time margins':
            from overnight_analog import time_marginals
            return time_marginals(self,c,d)
        if fam=='daily allocation':
            from overnight_analog import daily_allocation
            return daily_allocation(self,c,d)
        if fam=='weighted hierarchy':
            from overnight_wls import weighted_hierarchy
            return weighted_hierarchy(self,c,d)
        if fam=='weekly volumes':
            from overnight_weekly import adjust_weeks
            return adjust_weeks(self,c,d)
        if fam=='item shares':
            from overnight_shares import share_forecast
            return share_forecast(self,c,d)
        if fam=='product totals':
            from overnight_shares import product_balance
            return product_balance(self,c,d)
        if fam=='intermittent demand':
            from overnight_intermittent import adjust_intermittent
            return adjust_intermittent(self,c,d)
        if fam=='historical calibration':
            from overnight_calibrate import calibrated_forecast
            return calibrated_forecast(self,c['source'],d,c['calibration'])
        if fam in ('forecast blend','dev-fit blend'):
            left,right=c['members']
            return (1-c['weight'])*self.predict(left,d)+c['weight']*self.predict(right,d)
        if fam=='previous LightGBM':return ctx.get('tree+dept')
        if fam=='round-one blend':return ctx.get(ROOT)
        if fam=='prior search':
            # A checkout can regenerate the warm start from its archived recipe.
            previous = HERE / 'research'
            if d == 1913 and (previous / 'submission.csv').exists():
                frame = pd.read_csv(previous / 'submission.csv', nrows=len(self.meta))
                assert frame.id.equals((self.meta.item_id + '_' + self.meta.store_id + '_validation').rename('id'))
                return frame[COLS].to_numpy()
            manifest = previous / 'selection.json'
            if not manifest.exists():
                manifest = HERE.parent / 'results/warm_start.json'
            return ctx.get(json.loads(manifest.read_text())['winner'])
        cached=OUT/'cache';cached.mkdir(exist_ok=True)
        def component(family,params):
            key=sig([family,params]);file=cached/f'{family}-{key}-{d}.npy'
            if file.exists():return np.load(file,allow_pickle=False)
            if family=='calendar':out=calendar_totals(self.totals[d],ctx.groups,self.cal,params)
            elif family=='calendar analog':
                from overnight_analog import analog_totals
                out=analog_totals(self.totals[d],ctx.groups,self.cal,params)
            elif family=='seasonal GAM':
                from overnight_gam import seasonal_gam
                out=seasonal_gam(self.totals[d],ctx.groups,self.cal,params)
            elif family=='boost':out=boosted_totals(self.totals[d],ctx.groups,self.cal,params)
            elif family=='enhanced':out=enhanced_item_forecast(self.meta,self.s[:,:d],self.cal,self.p,params)
            elif family=='product network':
                from overnight_models import joint_product_forecast
                out=joint_product_forecast(self.meta,self.s[:,:d],self.cal,params)
            elif family=='direct stores':
                from overnight_direct import direct_stores
                out=direct_stores(self.meta,self.s[:,:d],self.cal,self.p,params)
            elif family=='stores':
                from overnight_store import weekly_stores
                out=weekly_stores(self.meta,self.s[:,:d],self.cal,self.p,params)
            elif family in ('recursive','simulation'):
                from overnight_recursive import recursive_forecast
                out=recursive_forecast(self.meta,self.s[:,:d],self.cal,self.p,params)
            else:raise KeyError(family)
            assert np.isfinite(out).all() and np.all(out>=0)
            temp=file.with_suffix('.new.npy');np.save(temp,out.astype('float32'));os.replace(temp,file)
            return np.load(file,allow_pickle=False)
        base_name=c.get('base','hybrid')
        if base_name=='raw hybrid':
            base=.25*ctx.get('tree')+.75*ctx.get('patch')
        elif base_name=='raw tree':
            base=ctx.get('tree')
        else:
            base=ctx.get(ROOT) if base_name=='hybrid' else ctx.get('tree+dept')
        if 'item' in c:
            ic=c['item']; new=component(ic['family'],ic['params'])
            base=base*(1-ic['mix'])+new*ic['mix']
        group=ctx.get('department')
        if 'group' in c:
            gc=c['group'];new=component(gc['family'],gc['params'])
            group=group*(1-gc['mix'])+new*gc['mix']
        result=reconcile(base.astype('float64'),ctx.ids,group.astype('float64'),c.get('reconciliation',1.))
        if 'upper' in c:
            from overnight_hierarchy import adjust_hierarchy
            result=adjust_hierarchy(result,self.meta,self.s[:,:d],self.cal,c['upper'],self.hierarchy_cache)
        if 'nodes' in c:
            from overnight_nodes import adjust_nodes
            result=adjust_nodes(result,self.meta,self.s[:,:d],self.cal,c['nodes'],self.node_cache)
        return result

def options(rng,grid):
    return {k:v[int(rng.integers(len(v)))] for k,v in grid.items()}
def propose(rows,attempt):
    if attempt<=3:return {'family':['previous LightGBM','round-one blend','prior search'][attempt-1]}
    rng=np.random.default_rng(42000+attempt)
    # Front-load distinct model families before allocating rounds to refinements.
    ix=attempt-4
    if attempt>=17:
        # The same model weights can be compared against several hierarchy choices cheaply.
        top=sorted([r for r in rows if 'base' in r['config']],key=lambda r:r['public'])[:5]
        if top and attempt%17==11:
            seeds=sorted([r for r in rows if r['family']=='regional calendar'],key=lambda r:r['public'])[:4]
            if seeds:
                c=dict(seeds[int(rng.integers(len(seeds)))]['config'])
                order=[[1],[2],[3],[5],[7],[8],[3,1],[7,3,1],[8,6,2]]
                c['levels']=order[int(rng.integers(len(order)))]
                c.pop('weights',None)
                c['weight']=float(rng.choice([.2,.45,.65,.9,1.]))
                c['restore']=float(rng.choice([0,.5,1.]))
                return c
        if top and attempt%18==5:
            past=[r for r in rows if r['family']=='matched weekdays']
            if past:
                c=dict(sorted(past,key=lambda r:r['public'])[int(rng.integers(min(4,len(past))))]['config'])
                params=dict(c['profile'])
                params.update(options(rng,dict(ridge=[.3,.7,1.5,3.,6.],pool=[0,.15,.35,.55],half_life=[365,650,1100,1900])))
                c['profile']=params;c['weight']=float(rng.choice([.35,.55,.8,1.]))
                return c
        if top and attempt%29==10:
            prior=[r for r in rows if r['family']=='upper network']
            if prior:
                parent=sorted(prior,key=lambda r:r['public'])[int(rng.integers(min(3,len(prior))))]['config']
                c=dict(parent)
                c['shape']=str(rng.choice(['daily','week','weekday','month']))
                c['levels']=[[9],[2],[3],[1],[9,3,1]][int(rng.integers(5))]
                c['weight']=float(rng.choice([.15,.35,.55,.8]))
                if rng.random()<.2:
                    c['net']=dict(c['net'],epochs=int(rng.choice([12,22,38])),hierarchy_weight=float(rng.choice([.25,.7,1.])))
                return c
        if top and attempt%12 in (1,8):
            peaks=sorted([r for r in rows if r['family']=='daily allocation'],key=lambda r:r['public'])[:4]
            if peaks:
                parent=peaks[int(rng.integers(len(peaks)))]['config']
                weight=options(rng,dict(week=[0,.25,.5,.75,1.],weekday=[0,.25,.5,.75,1.],
                                        cell=[.25,.55,.8,1.],total=[0,.08,.2],geometric=[False,True]))
                return dict(family='time margins',source=parent['source'],calendar=parent['calendar'],margins=weight)
        if top and attempt%25==12:
            anchors=sorted([r for r in rows if r['family'] in ('item shares','product totals','adjust blend','intermittent demand','expected count features')],key=lambda r:r['public'])[:6]
            nodes=[r for r in rows if 'nodes' in r['config']]
            if anchors and nodes:
                src=anchors[int(rng.integers(len(anchors)))]['config']
                par=nodes[int(rng.integers(len(nodes)))]['config']['nodes']['params']
                groups=[[1,2,3],[1,2,3,4,5],[1,2,3,4,5,6,7,8,9],[2,5,7,9]]
                rule=dict(params=par,penalty=float(rng.choice([.5,1.5,4.,10.])),mix=float(rng.choice([.2,.45,.7])),
                          levels=groups[int(rng.integers(len(groups)))])
                return dict(family='weighted hierarchy',source=src,wls=rule)
        if top and attempt%15==7:
            anchors=sorted([r for r in rows if r['family'] in ('adjust blend','intermittent demand','expected count features','historical calibration','item shares','product totals')],key=lambda r:r['public'])[:6]
            if anchors:
                src=anchors[int(rng.integers(len(anchors)))]['config']
                params=options(rng,dict(weeks=[120,165,205],loss=['regression','huber'],leaves=[11,23,47],
                                        rounds=[180,300,450],lr=[.03,.055,.075]))
                orders=[[1],[2],[3],[5],[9],[3,1],[9,3,2],[7,2],[9,5,1]]
                weekly=dict(params=params,levels=orders[int(rng.integers(len(orders)))],weight=float(rng.choice([.2,.4,.65,.85])))
                return dict(family='weekly volumes',source=src,weekly=weekly)
        if top and attempt%14==10:
            anchors=sorted([r for r in rows if r['family'] in ('adjust blend','intermittent demand','expected count features','historical calibration')],key=lambda r:r['public'])[:5]
            challengers=[r for r in rows if 'item' in r['config']]
            if anchors and challengers:
                source=anchors[int(rng.integers(len(anchors)))]['config']
                peer=challengers[int(rng.integers(len(challengers)))]['config']['item']
                challenger=dict(family='adjust blend',base='hybrid',item=dict(peer,mix=1.),reconciliation=0.)
                return dict(family='item shares',source=source,challenger=challenger,weight=float(rng.choice([.25,.5,.75,1.])),
                            gate=str(rng.choice(['sparse','all'])))
        if top and attempt%16==11:
            c=dict(top[int(rng.integers(len(top)))]['config'])
            opts=options(rng,dict(knot_days=[56,84,112,154],damping=[0,.35,.7,1.],harmonics=[2,4,6],
                                  half_life=[540,850,1500],smooth=[1,8,32,128],ridge=[.6,1.5,3.],local=[28,56,91]))
            c['family']='seasonal GAM'
            c['group']=dict(family='seasonal GAM',params=opts,mix=float(rng.choice([.4,.7,1.])))
            c['reconciliation']=float(rng.choice([.25,.5,.75]))
            return c
        if top and attempt%47==14 and sum(r['family']=='direct stores' for r in rows)<5:
            source=top[0]['config']
            c={key:source[key] for key in ['base','group'] if key in source}
            c['family']='direct stores'
            params=options(rng,dict(days=[550,730,1000],stride=[2,3],objective=['poisson','tweedie'],lr=[.035,.055],leaves=[31,63],
                                    power=[1.1,1.3],rounds=[350,600],seed=[24,91]))
            c['item']=dict(family='direct stores',params=params,mix=float(rng.choice([.35,.6,.85])))
            c['reconciliation']=float(rng.choice([.25,.5,.75]))
            return c
        if top and attempt%22==6:
            src=top[int(rng.integers(len(top)))]['config']
            method=options(rng,dict(method=['tsb','weekly'],occurrence=[.015,.04,.12,.22],
                                    size=[.03,.08,.2],season_weeks=[8,16,26],prior_units=[20,80,180]))
            return dict(family='intermittent demand',source=src,method=method,weight=float(rng.choice([.15,.35,.65])),
                        gate=str(rng.choice(['all','sparse','dense'])),preserve=float(rng.choice([0,.5,1.])))
        if top and attempt%27==3:
            roots=[r for r in top if 'item' in r['config']]
            if roots:
                parent=roots[int(rng.integers(len(roots)))]['config']
                source={k:parent[k] for k in ['base','group','item'] if k in parent}
                source['family']='adjust blend'
                rules=options(rng,dict(windows=[1,2],prior=[.15,.3,.45,.6],penalty=[.5,2,6,16],
                                       bias=[0,.25,.5],pool=['all','state','department','local']))
                return dict(family='historical calibration',source=source,calibration=rules)
        if top and attempt%21==0:
            roots=[r for r in rows if r['config'].get('item',{}).get('family') in ('stores','recursive')]
            if roots:
                family_name='stores' if any(r['config']['item']['family']=='stores' for r in roots) and rng.random()<.45 else 'recursive'
                options_by_family=[r for r in roots if r['config']['item']['family']==family_name]
                source=min(options_by_family or roots,key=lambda r:r['public'])['config']
                c={key:source[key] for key in ['base','group','upper','nodes','reconciliation'] if key in source}
                ic=source['item']
                c['family']='expected count features'
                params=dict(ic['params'],expected_counts=str(rng.choice(['poisson','empirical'])))
                c['item']=dict(family=ic['family'],params=params,mix=float(rng.choice([.3,.55,.75])))
                c['reconciliation']=float(rng.choice([.15,.3,.55,.8]))
                return c
        if top and attempt%19==0:
            c={'family':'product network','base':str(rng.choice(['hybrid','raw hybrid','tree']))}
            settings=dict(lr=.001,aggregate=.15,width=40,epochs=2,limit=150,seed=217)
            if any(r['family']=='product network' for r in rows):
                settings.update(options(rng,dict(lr=[.0007,.001,.0015],aggregate=[.04,.15,.35],
                                                 width=[32,40,48],epochs=[1,2,3],seed=[91,217])))
            c['item']=dict(family='product network',params=settings,mix=float(rng.choice([.5,.75,1.])))
            c['reconciliation']=float(rng.choice([0,.35,.65,.9]))
            return c
        if top and attempt%8==1:
            choices=[r for r in rows if 'item' in r['config']]
            if choices:
                source=(sorted(choices,key=lambda r:r['public'])[int(rng.integers(min(5,len(choices))))]
                        if rng.random()<.65 else choices[-1])['config']
                c={key:source[key] for key in ['group','upper','nodes'] if key in source}
                c['family']='item blend weights'
                c['base']=str(rng.choice(['raw hybrid','tree','raw tree','hybrid']))
                c['item']=dict(source['item'],mix=float(rng.choice([.15,.35,.55,.75,.9,1.])))
                c['reconciliation']=float(rng.choice([0,.15,.35,.6,.85]))
                return c
        if top and attempt%17==13:
            roots=[r for r in rows if r['config'].get('item',{}).get('family') in ('recursive','simulation')]
            if roots:
                source=sorted(roots,key=lambda r:r['public'])[int(rng.integers(min(3,len(roots))))]['config']
                settings=dict(source['item']['params'])
                settings.update(paths=int(rng.choice([3,5,8])),dispersion=float(rng.choice([0,.2,.5,1.])))
                c={key:source[key] for key in ['base','group','upper','nodes','reconciliation'] if key in source}
                c['family']='simulated demand'
                c['item']=dict(family='simulation',params=settings,mix=float(rng.choice([.35,.55,.75,1.])))
                c['reconciliation']=float(rng.choice([0,.25,.5,.75,1.]))
                return c
        if len(top)>=2 and attempt%9 in (0,5):
            dev_fit=attempt%9==5
            pool=[r for r in rows if 'members' not in r['config']]
            metric='dev_mean' if dev_fit else 'public'
            ranked=sorted(pool,key=lambda r:r[metric])
            left=ranked[int(rng.integers(min(3,len(ranked))))]
            rank_other=ranked
            # Take the best qualifying method from each model family to give diversity a chance.
            alternatives={}
            for r in rank_other:
                if r['key']!=left['key']:
                    typ=r['config'].get('item',{}).get('family',r['family'])
                    alternatives.setdefault(typ,r)
            right=list(alternatives.values())[int(rng.integers(len(alternatives)))]
            blend=dict(family='dev-fit blend' if dev_fit else 'forecast blend',members=[left['config'],right['config']],
                       source_trials=[left['trial'],right['trial']])
            if not dev_fit:blend['weight']=float(rng.choice([.12,.25,.4,.5,.65,.8]))
            return blend
        if top and attempt%11 in (2,7):
            parent=top[int(rng.integers(len(top)))]['config']
            c={key:parent[key] for key in ['base','item','group','upper','reconciliation'] if key in parent}
            c['family']='pooled hierarchy'
            candidates=[r['config']['nodes'] for r in rows if 'nodes' in r['config']]
            if candidates and rng.random()<.68:
                params=candidates[int(rng.integers(len(candidates)))]['params']
            else:
                params=options(rng,dict(weeks=[104,156,208],rounds=[200,350,500],loss=['regression','huber'],
                                        leaves=[15,31,63],lr=[.035,.05,.075],minleaf=[80,150,250]))
            orders=[[1],[2],[2,1],[4,2,1],[7,3,1],[9,3,2],[8,5,2],[9,7,3,1],[8,6,2],[9,7,5]]
            c['nodes']=dict(params=params, levels=orders[int(rng.integers(len(orders)))], mix=float(rng.choice([.25,.5,.75,1.])))
            return c
        sector=attempt%13
        if top and sector in (1,3,6,8,12):
            parent=top[int(rng.integers(len(top)))]['config']
            c={key:parent[key] for key in ['base','item','group'] if key in parent}
            c['family']='upper hierarchy' if sector in (1,6,12) else 'partial reconciliation'
            c['reconciliation']=float(rng.choice([0,.25,.5,.75,1.]))
            if c['family']=='upper hierarchy':
                choices=[['store'],['state_department'],['store_category'],['state_category'],
                         ['state_department','store'],['state_category','store_category','store']]
                scales=dict(CAL)
                scales.update(options(rng,{'half':[14,21,28,42,56], 'annual':[.1,.35,.6], 'shrink':[.5,1.,2.]}))
                c['upper']=dict(levels=choices[int(rng.integers(len(choices)))],
                                calendar=scales,weight=float(rng.choice([.2,.35,.5,.7,1.])))
            return c
        if top and sector==4:
            parent=top[0]['config']
            c={key:parent[key] for key in ['base','group','upper'] if key in parent}
            c['family']='stores'
            settings=dict(days=540,stride=3,lr=.055,power=1.15,leaves=31,rounds=360,seed=42)
            if any(r['family']=='stores' for r in rows):
                settings.update(options(rng,{'days':[365,540,730,900],'stride':[2,3,4],
                                             'leaves':[31,63,95],'rounds':[240,360,480], 'power':[1.1,1.3,1.5]}))
            c['item']=dict(family='stores',params=settings,mix=float(rng.choice([.5,.75,1.])))
            c['reconciliation']=float(rng.choice([0,.3,.6,.85]))
            return c
    family=(['calendar','calendar','boost','enhanced','recursive','combine','calendar','boost','enhanced','combine']
            [ix%10])
    gp=[r for r in rows if 'group' in r['config']]
    ip=[r for r in rows if 'item' in r['config']]
    if family=='combine' and not (gp and ip):family='calendar'
    c={'family':family,'base':'hybrid' if rng.random()<.85 else 'tree'}
    if family=='combine':
        a=sorted(gp,key=lambda r:.65*r['public']+.35*r['dev_mean'])[:4]
        b=sorted(ip,key=lambda r:.65*r['public']+.35*r['dev_mean'])[:4]
        c['group']=dict(a[int(rng.integers(len(a)))]['config']['group'])
        c['item']=dict(b[int(rng.integers(len(b)))]['config']['item'])
        for name in ('group','item'):c[name]['mix']=round(float(rng.uniform(.25,1)),2)
        return c
    if family=='calendar':
        params=dict(CAL) if ix==0 else options(rng,dict(
            smooth=[29,43,57,85,113],years_decay=[365,540,840,1200,2000],shrink=[.25,.5,1,2,4],
            half=[12,18,25,35,49,70],annual=[0,.2,.35,.55,.8],trend=[0,.2,.4,.65]))
    elif family=='boost':
        params=options(rng,dict(loss=['regression','regression','huber','tweedie'],lr=[.025,.04,.06,.08],
            leaves=[11,15,23,31,47,63],minleaf=[45,90,140,240],origins=[104,140,156,180,208,230],rounds=[200,300,420,540]))
    elif family=='enhanced':
        params=dict(ITEM) if ix<10 else options(rng,dict(loss=['poisson','tweedie','tweedie'],lr=[.045,.065,.085],
            leaves=[31,63,95],origins=[52,78,104],samples=[1,2],seed=[17,42,91],rounds=[220,330,430],power=[1.1,1.25,1.45]))
    else:
        params=dict(REC) if ix<10 else options(rng,dict(loss=['poisson','tweedie','tweedie'],lr=[.04,.06,.08],
            leaves=[31,63,95],days=[365,500,730],stride=[3,4,5,7],rounds=[220,330,450],power=[1.1,1.25,1.45],seed=[17,42,91]))
    side='item' if family in ('enhanced','recursive') else 'group'
    # Some trials perturb one parameter of a good configuration; others explore fresh combinations.
    same=[r for r in rows if r['family']==family]
    if len(same)>=3 and rng.random()<.58:
        top=sorted(same,key=lambda r:.65*r['public']+.35*r['dev_mean'])[:3]
        prev=dict(top[int(rng.integers(len(top)))]['config'][side]['params'])
        for k in rng.choice(list(params),size=2,replace=False):prev[k]=params[k]
        params=prev
    c[side]={'family':family,'params':params,'mix':float(rng.choice([.3,.5,.7,.85,1.]))}
    if side=='item' and gp:
        c['group']=min(gp,key=lambda r:.65*r['public']+.35*r['dev_mean'])['config']['group']
    return c

def fit_development_weight(run,c):
    from scipy.optimize import minimize_scalar
    terms=[]
    for cutoff in CUTOFFS[:2]:
        scorer=run.metric(cutoff)
        a,b=(scorer.group@run.predict(cfg,cutoff) for cfg in c['members'])
        terms.append((a-scorer.actual,b-a,scorer.weights))
    def loss(weight):
        return sum(float(w@np.sqrt(np.mean((start+weight*step)**2,axis=1))) for start,step,w in terms)/2
    solution=minimize_scalar(loss,method='bounded',bounds=(0,1),options={'xatol':.001})
    c['weight']=round(min([0.,float(solution.x),1.],key=loss),4)


def export(run,best,destination=OUT):
    # Freeze the public predictions that won before refitting through day 1941.
    held=pd.read_csv(OUT/'best_public.csv.gz')
    assert held[KEY].equals(run.meta[KEY])
    future=run.predict(best['config'],1941)
    prefix=run.meta.item_id+'_'+run.meta.store_id
    both=pd.concat([held[COLS].set_axis(prefix+'_validation'),pd.DataFrame(future,columns=COLS,index=prefix+'_evaluation')])
    template = HERE / 'data/sample_submission.csv'
    if template.exists():
        tpl = pd.read_csv(template, usecols=['id']).id
    else:
        tpl = pd.concat([prefix + '_validation', prefix + '_evaluation'], ignore_index=True)
    assert both.index.is_unique and len(both)==len(tpl)==60980 and set(both.index)==set(tpl)
    aligned=both.loc[tpl].rename_axis('id')
    assert np.isfinite(aligned.to_numpy()).all() and (aligned>=0).all().all()
    tmp=destination/'submission.new.csv';aligned.to_csv(tmp,float_format='%.10g');os.replace(tmp,destination/'submission.csv')
    js(destination/'submission_check.json',dict(key=best['key'],public=best['public'],dev_mean=best['dev_mean'],
      generated=now(),sha256=hashlib.sha256((destination/'submission.csv').read_bytes()).hexdigest(),rows=60980,columns=29))

def freeze_consistency_comparison(run,rows):
    baseline=rows[0]
    best=min(rows,key=lambda r:max(r[k]/baseline[k] for k in ('early','middle','public')))
    manifest=OUT/'consistency_selection.json'
    old=readj(manifest,{})
    if old.get('key')==best['key']:return
    prediction=run.predict(best['config'],1941)
    assert prediction.shape==(30490,28) and np.isfinite(prediction).all() and (prediction>=0).all()
    tmp=OUT/'consistency_evaluation.new.npy'
    np.save(tmp,prediction.astype('float32'));os.replace(tmp,OUT/'consistency_evaluation.npy')
    js(manifest,dict(trial=best['trial'],key=best['key'],public=best['public'],dev_mean=best['dev_mean'],
                     frozen=now(),rule='Lowest worst relative WRMSSE compared with LightGBM over the three tuning windows. Ties use the earliest trial.',
                     sha256=hashlib.sha256((OUT/'consistency_evaluation.npy').read_bytes()).hexdigest()))


class SearchWindowClosed(Exception):
    pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    budget = p.add_mutually_exclusive_group(required=True)
    budget.add_argument('--deadline', type=float, help='End time as a Unix timestamp')
    budget.add_argument('--hours', type=float, help='Wall-clock budget in hours, e.g. 6')
    p.add_argument('--export-only', action='store_true')
    args = p.parse_args()
    if args.hours is not None:
        if args.hours <= 0.3:
            p.error('Allow more than 18 minutes, which the search reserves for export.')
        args.deadline = time.time() + args.hours * 3600
    OUT.mkdir(exist_ok=True)
    rows=records();run=Run()
    if args.export_only:
        export(run,readj(OUT/'best.json',{}));return
    attempt=len(rows); seen={r['key'] for r in rows}
    status_path=OUT/'status.json'
    def status(phase,**kw):
        js(status_path,dict(phase=phase,pid=os.getpid(),updated=now(),
                            deadline=datetime.fromtimestamp(args.deadline,IST).isoformat(),completed=len(rows),**kw))
    while time.time()<args.deadline-18*60:
        reload_file=OUT/'reload.request'
        if reload_file.exists():
            reload_file.unlink()
            os.execv(sys.executable, [sys.executable, '-u', __file__, '--deadline', str(args.deadline)])
        attempt+=1
        suggestions=OUT/'proposals.jsonl'
        pending=(json.loads(line) for line in suggestions.read_text().splitlines() if line) if suggestions.exists() else ()
        c=next((recipe for recipe in pending if sig(recipe) not in seen),None)
        if c is None:c=propose(rows,attempt)
        if c['family']=='dev-fit blend':fit_development_weight(run,c)
        key=sig(c)
        if key in seen:continue
        if time.time()>args.deadline-48*60 and c['family'] in ('direct stores','stores','product network','historical calibration','historical profiles','expected count features','simulated demand'):
            seen.add(key)
            continue
        # Preserve a verified, usable submission while the longer search is still exploring.
        checkpoint=OUT/'checkpoint'
        current_best=readj(OUT/'best.json',{})
        if current_best and len(rows)>=12:
            manifest=checkpoint/'submission_check.json'
            elapsed=time.time()-manifest.stat().st_mtime if manifest.exists() else float('inf')
            old=readj(manifest,{'public':float('inf')})
            gain=old['public']-current_best['public']
            final_hour=time.time()>=args.deadline-60*60
            if gain>0 and (elapsed>=3600 or (gain>=.001 and elapsed>=1200) or (gain>=.015 and elapsed>=180)
                           or (final_hour and elapsed>=180)):
                checkpoint.mkdir(exist_ok=True)
                status('saving checkpoint',winner=current_best['key'])
                export(run,current_best,checkpoint)
        alt_file=OUT/'consistency_selection.json'
        if len(rows)>100 and (not alt_file.exists() or time.time()-alt_file.stat().st_mtime>3600):
            if time.time()<args.deadline-48*60:
                freeze_consistency_comparison(run,rows)
        start=time.time();status('fitting',family=c['family'],key=key)
        try:
            vals={}
            for d,name in zip(CUTOFFS,DATES):
                if time.time()>=args.deadline-18*60:raise SearchWindowClosed()
                fc=run.predict(c,d);vals[name]=run.metric(d)(fc)
            if attempt in (1,2,3):
                expected={1:REF,2:.5631901794196333,3:.5723290757573137}[attempt]
                np.testing.assert_allclose(vals['public'],expected,atol=2e-7,rtol=0)
            prev=min((r['public'] for r in rows),default=float('inf'))
            row=dict(trial=len(rows)+1,key=key,config=c,family=c['family'],**vals,
                     dev_mean=(vals['early']+vals['middle'])/2,best_public=min(prev,vals['public']),
                     seconds=round(time.time()-start,2),finished=now())
            if row['public']<prev:
                f=pd.concat([run.meta[KEY],pd.DataFrame(fc,columns=COLS)],axis=1)
                tmp=OUT/'best_public.new.csv.gz';f.to_csv(tmp,index=False,float_format='%.10g')
                os.replace(tmp,OUT/'best_public.csv.gz');js(OUT/'best.json',row)
            log(OUT/'trials.jsonl',row);rows.append(row);seen.add(key);save_table(rows)
            print('Trial',len(rows),c['family'],vals['public'],row['dev_mean'],flush=True)
            status('between trials',best_public=row['best_public'])
            cache=OUT/'cache'
            if cache.exists():
                files=sorted(cache.glob('*.npy'),key=lambda f:f.stat().st_mtime)
                size=sum(f.stat().st_size for f in files)
                for file in files:
                    if size<1_800_000_000:break
                    size-=file.stat().st_size;file.unlink()
        except SearchWindowClosed:
            break
        except Exception:
            log(OUT/'errors.jsonl',dict(when=now(),key=key,config=c,error=traceback.format_exc()))
            print('Failed',key,traceback.format_exc(),flush=True);seen.add(key)
            if len(rows)==0:raise
    status('exporting')
    best=readj(OUT/'best.json',{})
    checkpoint=OUT/'checkpoint'
    proof=readj(checkpoint/'submission_check.json',{})
    if proof.get('key')==best['key'] and hashlib.sha256((checkpoint/'submission.csv').read_bytes()).hexdigest()==proof['sha256']:
        tmp=OUT/'submission.new.csv'
        shutil.copyfile(checkpoint/'submission.csv',tmp)
        os.replace(tmp,OUT/'submission.csv')
        js(OUT/'submission_check.json',proof)
    else:
        export(run,best)
    from overnight_report import finish_report
    previous=run.predict({'family':'previous LightGBM'},1941)
    ids=run.meta.item_id+'_'+run.meta.store_id+'_evaluation'
    baseline_final=pd.DataFrame(previous,index=ids,columns=COLS)
    if time.time()<args.deadline-10*60:freeze_consistency_comparison(run,rows)
    alt=readj(OUT/'consistency_selection.json',{})
    alt_frame=None
    if alt:
        path=OUT/'consistency_evaluation.npy'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==alt['sha256']
        alt_frame=pd.DataFrame(np.load(path,allow_pickle=False),index=ids,columns=COLS)
    finish_report(OUT,rows,best,baseline_final,alt_frame,alt)
    status('complete',best=best['public'],winner=best['key'])
if __name__=='__main__':main()
