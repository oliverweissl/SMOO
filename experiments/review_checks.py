"""Checks for reviewer questions: early stops, selection rule, Driving threshold, common inputs, Human* tests, replay within targets.

No model needed. Usage: python -m experiments.review_checks (after `python -m experiments.replay report`)
"""
import warnings; warnings.filterwarnings('ignore')
import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from experiments import rq_random_search as R
from experiments.analysis import rq12_stats as Q
from experiments.paper_assets import import_rq3
from experiments.analysis.termination import add_cumulative_asr_outcomes
pd.set_option('display.width',230,'display.max_columns',40)
def prep(d):
    d=R.success_only(d); d=add_cumulative_asr_outcomes(d,iou_threshold=.25)
    J=[json.load(open(p)) for p in d._result_json_path]
    d=d.copy(); d['stop']=[j['early_stop_generation'] is not None for j in J]; d['gen1']=[j['early_stop_generation']==1 for j in J]; d['ev']=[j['total_evaluations'] for j in J]
    d['malf']=d.termination_type.eq('JSON malformed'); d['asr']=d.asr.astype(bool); d['key']=d.obj_category+'/'+d.filename.astype(str)
    return d
ga=prep(R.load_nsga2()); rs=prep(R.load_all_results(models=['qwen','kimi','intern','nemotron'],results_root=R.RANDOM_SEARCH_ROOT))
for n,d in (('MoST',ga),('RS',rs)):
    print('==',n,len(d)); m=d[d.malf]; print('malformed',len(m),'stopped early',m.stop.mean(),'gen1',m.gen1.mean(),'mean ev',m.ev.mean())
    print(m.groupby('model')[['stop','gen1','ev']].agg(['mean','count']).round(2).to_string())
    x=d[d.stop&~d.malf]; print('stopped, readable',len(x),'returned meets targets',x.asr.mean(),'not',(~x.asr).sum()); print(x[~x.asr].assign(iou=x.final_iou>.25,img=x.img_dist>.1,txt=x.txt_dist>.3)[['iou','img','txt']].sum().to_dict()); print((~x.asr).groupby([x.genome_mode]).agg(['sum','count']).to_string())
    print('ASR nonmalformed by model/mode'); print(d[~d.malf].groupby(['model','genome_mode']).asr.mean().unstack().round(3).to_string())
    print('stopped anyway (upper ASR readable)',(d.stop&~d.malf).groupby(d.genome_mode).mean().round(3).to_dict(), 'ASR', d.groupby('genome_mode').asr.mean().round(3).to_dict())
u=ga[ga.obj_category=='udacity']; b=u.drop_duplicates(['model','key']); print('driving baseline',b.baseline_iou.describe().round(3).to_dict(),'below .3',(b.baseline_iou<.3).sum(),'<.35',(b.baseline_iou<.35).sum(),len(b))
u=u.assign(rel=(u.baseline_iou-u.final_iou)/u.baseline_iou); a=u[u.asr]; print('driving ASR',u.asr.mean(),'successes with >=50% drop',(a.rel>=.5).mean(),len(a),'median drop',a.rel.median())
print(u.assign(asr50=u.asr&(u.rel>=.5)).groupby(['model','genome_mode'])[['asr','asr50']].mean().round(2).unstack().to_string())
# common inputs
k=[set(ga[(ga.model==m)&(ga.genome_mode=='multi')].key) for m in ['qwen','kimi','intern','nemotron']]; c=set.intersection(*k); print('common to 4',len(c)); g=ga[ga.key.isin(c)]; print(g.groupby(['model','genome_mode'])[['asr','malf']].mean().round(2).unstack().to_string())
# exclude human
q=import_rq3(); from pathlib import Path
meta=q.load_case_metadata(Path('survey')); meta=q.rescore_with_all_boxes(meta,Path('survey'),Path('dataset')); L=q.load_case_lookup(Path('survey'))
rt=q.compute_human_task_iou(q.load_survey(Path('experiments/survey_responses.csv')),L,meta); print(rt.columns.tolist())
rt['h0']=pd.to_numeric(rt.iou_adjusted).fillna(0); rt['h']=pd.to_numeric(rt.iou_adjusted)
ch=q.case_human_iou(rt); print(ch.columns.tolist())
cc=rt.groupby('case_id').agg(h0=('h0','mean'),h=('h','mean'),n=('h0','size')).join(ch[[x for x in ch.columns if x not in('h0','h','n')]])
mk=[x for x in cc.columns if 'iou' in x.lower()]; print(cc[mk].mean().to_dict())
vi=[meta[i].get('final_iou',meta[i].get('vlm_iou',meta[i].get('model_iou'))) for i in cc.index]; print(list(meta[cc.index[0]].keys()))
c, m = cc, meta
# replay
r=pd.read_csv('experiments/stats/replay.csv'); f=r[(r.set=='search')&(r['first']!='none')]; o=f[f.source==f.target].set_index('id').fails; t=f[f.source!=f.target].groupby('id').fails.agg(['sum','count']); one=f.drop_duplicates('id').set_index('id').join(t); one['own']=o; z=one[one.own&one['count'].notna()]; z=z.assign(only=z['sum']==0,all=z['sum']==z['count'])
print('within',z.within.sum(),len(z)); print(z[z.within].groupby('first')[['only','all']].mean().round(3).join(z[z.within].groupby('first').size().rename('n')).to_string()); print(z[z.within].groupby('source')[['only']].mean().round(3).T.to_string()); print(z.groupby('count')[['only','all']].mean().round(3).join(z.groupby('count').size().rename('n')).to_string()); print(z.groupby(['first','count']).only.agg(['mean','size']).round(2).unstack().to_string())
w=f.drop_duplicates('id'); print('failing 1838: within',w.within.sum(),'outside',(~w.within).sum(), w['first'].value_counts().to_dict())
from src.manipulator.pertubation_manipulator._image_pertubation_manipulator import ImagePertubationManipulator
import cv2
for a,s in zip((2,3,5,7,10),(.4,.75,.9,1.2,1.5)):
    dx=cv2.GaussianBlur(np.random.uniform(-1,1,(1000,1000))*a,(0,0),s); print('elastic',a,s,'std',dx.std().round(2),'max',abs(dx).max().round(2))

c['v']=[float(m[i]['model_iou'] or 0) for i in c.index]
s=pd.read_csv('experiments/stats/replay.csv').query("set=='study'").copy(); s['cid']=s.id.str.split('/',n=1).str[1]; ft=s.drop_duplicates('cid').set_index('cid')['first']
c.index=c.index.astype(str)
print('cases with replay',len(ft)); c['type']=ft.reindex(c.index)
c['fail']=c.v<=.25; print('failing (iou<=.25)',c.fail.sum(),len(c), c.groupby('model').fail.sum().to_dict())
def t(d,n):
    print(n,'n',len(d),'Human* %.3f vlm %.3f p=%.2g'%(d.h0.mean(),d.v.mean(),wilcoxon(d.h0,d.v).pvalue))
t(c,'all'); t(c[c.fail],'failing'); t(c[~c.fail],'nonfailing')
for k,g in c.groupby('model'): t(g,k); t(g[g.fail],k+' failing')
nm=c[~((c.v==0)&(c.model=='kimi'))]; t(nm,'without kimi zero')
print('raters n per case',c.n.describe().to_dict(), 'case-level accept by model',c.groupby('model').accept_rate.mean().round(3).to_dict(),c.groupby('modality').accept_rate.mean().round(3).to_dict(),'weighted',(c.accept_rate*c.n).sum()/c.n.sum(),c.accept_rate.mean())
print('chance majority: maj',(c.accept_rate>.5).sum())
