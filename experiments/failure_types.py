"""Failure types by regime and model, their agreement across models, and human acceptance per type.

Usage: python -m experiments.failure_types
"""
import json
import numpy as np, pandas as pd
from pathlib import Path
from itertools import combinations
from scipy.stats import mannwhitneyu, chi2
from experiments.analysis import rq12_stats as r
from experiments.analysis.termination import classify_termination
from experiments.paper_assets import import_rq3
pd.set_option('display.width',200)
d=r.load(False)
d['type']=np.select([d.termination_type.eq('JSON malformed'),d.termination_type.eq('No objects found'),d.asr_bbox.astype(bool)],['malformed','empty','wrong'],'none')
rng=np.random.default_rng(0)
print('agreement, permuted within scene')
rows=[]
for mode,g in d.groupby('genome_mode'):
    w=g.pivot_table(index=['obj_category','filename'],columns='model',values='type',aggfunc='first')
    for a,b in combinations(w.columns,2):
        x=w[[a,b]].dropna(); x=x[(x[a]!='none')&(x[b]!='none')].reset_index()
        obs=(x[a]==x[b]).mean(); grp=[i.to_numpy() for _,i in x.groupby('obj_category').groups.items()]
        A,B=x[a].to_numpy(),x[b].to_numpy(); ps=[]
        for _ in range(5000):
            C=B.copy()
            for i in grp: C[i]=B[rng.permutation(i)]
            ps.append((A==C).mean())
        ps=np.array(ps); rows.append((mode,a,b,len(x),obs,ps.mean(),(np.sum(ps>=obs-1e-9)+1)/5001))
t=pd.DataFrame(rows,columns='mode a b n same chance p'.split()); t['holm']=r.holm(t.p); print(t.round(3).to_string())
# text distance: empty vs wrong, text-only and joint
for m in ['qwen','nemotron','kimi']:
    for mo in ['text','multi']:
        g=d[(d.model==m)&(d.genome_mode==mo)]; e,w=g[g.type=='empty'].txt_dist,g[g.type=='wrong'].txt_dist
        print(m,mo,'txt_dist empty/wrong median',round(e.median(),3),round(w.median(),3),len(e),len(w),'p',mannwhitneyu(e,w).pvalue)
# type x regime dependence within model: paired text-only vs image-only among all runs -> permutation (swap within seed)
for m,g in d[d.type!='none'].groupby('model'):
    w=g.pivot_table(index=['obj_category','filename'],columns='genome_mode',values='type',aggfunc='first')
    x=w[['image','text']].dropna().to_numpy(); T=['empty','malformed','wrong']
    st=lambda y:sum(((y[:,0]==k).sum()-(y[:,1]==k).sum())**2 for k in T); o=st(x); c=0
    for _ in range(5000):
        s=rng.random(len(x))<.5; y=np.where(s[:,None],x[:,::-1],x); c+=st(y)>=o
    print('type image vs text',m,len(x),'p',(c+1)/5001,[((x[:,0]==k).mean().round(2),(x[:,1]==k).mean().round(2)) for k in T])
# human study
root=Path('.').resolve(); q=import_rq3(); sv=str(root/'survey')
meta=q.rescore_with_all_boxes(q.load_case_metadata(sv),sv,str(root/'dataset'))
c=q.case_human_iou(q.compute_human_task_iou(q.load_survey('experiments/survey_responses.csv'),q.load_case_lookup(sv),meta))
man={x['survey_case_id']:x['directory'] for x in json.load(open(sv+'/samples/manifest.json'))['cases']}
for i in c.index:
    res=json.load(open(f'{sv}/samples/{man[i]}/metadata.json'))['result']; v=res['vlm_output']
    if i==c.index[0]: print(res.keys(),v.keys())
    pred=v.get('parsed_predictions'); fc=str(res.get('fail_code') or v.get('fail_code') or v.get('error') or '')
    t0=classify_termination(dict(status='success',fail_code=fc,pred_count=len(pred or [])))
    c.loc[i,'type']={'JSON malformed':'malformed','No objects found':'empty'}.get(t0,('wrong' if meta[i]['model_iou']<=.25 else 'none') if t0.startswith('Term') else t0); c.loc[i,'fc']=fc[:60]
print(c.groupby('type')[['accept_rate','reject_text_rate','reject_image_rate','iou_given_accept','iou_robust']].mean().round(3), c.type.value_counts())
print(c.groupby(['modality','type']).accept_rate.agg(['mean','count']).round(3)); print(c.groupby(['model','type']).accept_rate.agg(['mean','count']).round(3)); print(c.fc.value_counts().head())
x=c[c.modality!='unimodal/image']; print('empty vs wrong accept, prompt changed',mannwhitneyu(x[x.type=='empty'].accept_rate,x[x.type=='wrong'].accept_rate), 'all',mannwhitneyu(c[c.type=='empty'].accept_rate,c[c.type=='wrong'].accept_rate))
