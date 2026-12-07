"""Plot every measured configuration and the incumbent after each trial."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import pandas as pd
import numpy as np

OUT=Path(__file__).resolve().parent/'research'


def label(recipe):
    names={'last_week':'Repeat last week','four_weekdays':'Four-week average','tree':'LightGBM',
           'tree+dept':'Department totals','ridge+dept':'Ridge + totals','patch+dept':'Transformer + totals',
           'patch_slow':'Lower learning rate','patch_tweedie':'Tweedie loss','patch_2pass':'Two training passes',
           'patch_wide':'Wider transformer','mlp_patch':'Patch MLP','linear_patch':'Linear patch encoder',
           'gru_patch':'GRU','patch_seed':'Second seed'}
    if recipe in names:
        return names[recipe]
    if recipe.startswith('blend:'):
        return f'{float(recipe.split(":")[-1]):.0%} transformer'
    if recipe.startswith('country@'):
        return f'{float(recipe.split("@")[-1]):.0%} product adjustment'
    if recipe.startswith('adjust~'):
        _,_,g,f=recipe.split('~')
        groups={'longhistory':'Longer history','recent':'Recent history','tweedie':'Tweedie totals','l1':'Absolute loss',
                'shallower':'Shallower trees','deeper':'Deeper trees'}
        return f'{groups[g]} ({float(f):.0%})'
    if recipe.startswith('mix|'):
        return f'{float(recipe.split("|")[-1]):.0%} challenger'
    return names.get(recipe.removesuffix('+dept'), recipe)


def plot():
    data=pd.read_csv(OUT/'trials.csv')
    green='#148851'; line='#49af78'; gray='#b9c0c4'; ink='#17242b'
    fig,(ax,zoom)=plt.subplots(2,1,figsize=(13,8),gridspec_kw={'height_ratios':[2.5,1.35]})
    fig.subplots_adjust(left=.086,right=.976,top=.855,bottom=.11,hspace=.37)
    for axis in (ax,zoom):
        axis.set_axisbelow(True)
        axis.grid(axis='both',color='#e8edef',lw=.8)
        axis.spines[['top','right']].set_visible(False)
        axis.spines[['bottom','left']].set_color('#acb5b9')
        axis.tick_params(colors=ink,labelsize=9,length=3)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=12,integer=True))
        axis.step(data.trial,data.best_so_far,where='post',color=line,lw=2.2,zorder=2)
        for kept,color,size in [(False,gray,33),(True,green,51)]:
            d=data[(data.decision=='keep')==kept]
            axis.scatter(d.trial,d.mean_wrmsse,s=size,c=color,edgecolor='white',lw=.7,zorder=3)
        axis.set_xlim(.3,len(data)+1.5)
    ax.set_ylim(data.best_so_far.min()-.018, data.mean_wrmsse.max()+.056)
    ax.set_ylabel('Mean development WRMSSE',fontsize=11)
    for row in data.iloc[:4].itertuples():
        ax.annotate(label(row.recipe),(row.trial,row.mean_wrmsse),xytext=(6,6),textcoords='offset points',
                    fontsize=9,color=green,rotation=25)
    detail=data[(data.trial>=4)&(data.decision=='keep')]
    zoom_lo=detail.mean_wrmsse.min()
    span=max(.0065,detail.mean_wrmsse.max()-zoom_lo)
    zoom.set_ylim(zoom_lo-span*.24,zoom_lo+span*1.6)
    zoom.set_xlim(3.5,len(data)+1.5)
    zoom.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    zoom.set_title('Detail from the first reconciled model onward',loc='left',fontsize=10,color=ink)
    zoom.set_ylabel('Mean WRMSSE',fontsize=11)
    zoom.set_xlabel('Experiment number',fontsize=11)
    # Space neighbouring labels vertically, put the last label inside the plot.
    for pos,row in enumerate(detail.itertuples()):
        far_right=row.trial>len(data)-3
        offset=(1,9+12*(pos%2)) if not far_right else (-3,11)
        zoom.annotate(label(row.recipe),(row.trial,row.mean_wrmsse),xytext=offset,textcoords='offset points',
                      fontsize=8,color=green,rotation=23,ha='right' if far_right else 'left')
    count=(data.decision=='keep').sum()-1
    fig.text(.086,.944,'M5 forecasting autoresearch',fontsize=24,color=ink,weight='bold')
    fig.text(.086,.895,f'{len(data)} measured configurations   ·   {count} improvements after baseline   ·   Lower WRMSSE is better',
             fontsize=12,color='#4b606a')
    ax.legend(handles=[Line2D([],[],marker='o',linestyle='',color=gray,label='Discarded'),
                       Line2D([],[],marker='o',linestyle='',color=green,label='Kept'),
                       Line2D([],[],color=line,lw=2,label='Running best')],loc='upper right',frameon=False,
              fontsize=10)
    fig.text(.086,.025,'Selection uses two 28-day backtests across all 30,490 item–store series. Each dot is a scored forecasting recipe.',fontsize=9,color='#52626a')
    for suffix in ['png','pdf']:
        fig.savefig(OUT/f'progress.{suffix}',dpi=155,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    plot()
