"""Validity proxies of MoST and random search cases on paired inputs (no human ratings of random search cases).

Set MODELS to the models whose random search is finished. Usage: python -m experiments.search_validity
"""
import json
MODELS = ['qwen', 'kimi', 'intern', 'nemotron']
import numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from experiments import rq_random_search as R
from experiments.analysis.loader import RESULTS_ROOT
from experiments.analysis.rq12_stats import mcnemar_exact
from experiments.paper_assets import import_rq3
pd.set_option('display.width',220,'display.max_columns',30)
q=import_rq3(); sv='survey'
meta=q.load_case_metadata(sv)
c=q.case_human_iou(q.compute_human_task_iou(q.load_survey('experiments/survey_responses.csv'),q.load_case_lookup(sv),meta))
n=q.compute_human_task_iou(q.load_survey('experiments/survey_responses.csv'),q.load_case_lookup(sv),meta).groupby('case_id').size()
man={x['survey_case_id']:x['directory'] for x in json.load(open(sv+'/samples/manifest.json'))['cases']}
for i in c.index:
    o=json.load(open(f'{sv}/samples/{man[i]}/metadata.json'))['result']['objectives']; c.loc[i,['img','txt']]=o['img_dist'],o['txt_dist']
def fit(c):
    X=np.column_stack([np.ones(len(c)),c.img,c.txt]); N=n[c.index].to_numpy() if c.index.is_unique else n.reindex(c.index).to_numpy(); y=c.accept_rate.to_numpy()*N
    return minimize(lambda b:np.sum(N*np.logaddexp(0,X@b)-y*(X@b)),np.zeros(3),method='BFGS').x
b=fit(c); rng=np.random.default_rng(0); B=[fit(c.iloc[rng.integers(0,len(c),len(c))]) for _ in range(500)]
print('fit',b,'CI',np.percentile(B,[2.5,97.5],axis=0))
# paired
ga=R.success_only(R.load_nsga2()); rs=R.success_only(R.load_all_results(models=MODELS,results_root=R.RANDOM_SEARCH_ROOT))
def prep(d):
    d=d[d.model.isin(MODELS)]; d=R.compute_text_metrics(R.compute_image_metrics(d)); d=R.add_cumulative_asr_outcomes(d,iou_threshold=.25)
    d['fail']=d.asr_bbox_empty.astype(bool); d['wrong']=d.asr_bbox.astype(bool); d['empty']=d.termination_type.eq('No objects found'); d['malf']=d.termination_type.eq('JSON malformed')
    d['within']=d.img_dist.le(.1)&d.txt_dist.le(.3); d['pacc']=1/(1+np.exp(-(b[0]+b[1]*d.img_dist+b[2]*d.txt_dist)))
    return d[R.KEY+['fail','wrong','empty','malf','asr','within','img_dist','txt_dist','ms_ssim','ned','pacc','_result_json_path']]
p=prep(ga).merge(prep(rs),on=R.KEY,suffixes=('_m','_r'))
p=p[[R._targets(x)==R._targets(y) for x,y in zip(p._result_json_path_m,p._result_json_path_r)]]
elig=prep(ga).groupby(['model','genome_mode']).size(); print('eligible',elig.to_dict())
for (m,g),d in p.groupby(['model','genome_mode']):
  for lab,s in (('all',d),('both fail',d[d.fail_m&d.fail_r])):
    print('\n',m,g,lab,'n',len(s))
    for k in ['within','empty','wrong','malf','img_dist','txt_dist','ms_ssim','ned','pacc']:
        x,y=s[k+'_m'],s[k+'_r']
        if s.empty or x.isna().all(): continue
        if x.dtype==bool: pv=mcnemar_exact(x,y)
        else:
            e=(x-y).astype(float); pv=1 if np.allclose(e,0) else wilcoxon(x,y).pvalue
        print(f'  {k:9s} MoST {x.mean():.3f} RS {y.mean():.3f} p={pv:.2g}')
