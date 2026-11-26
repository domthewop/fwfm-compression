"""Generate summary statistics and plots from experimental results."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--results-dir', type=Path, default=ROOT/'results')
parser.add_argument('--out', type=Path, default=ROOT/'analysis'/'generated')
args = parser.parse_args()
RESULTS, OUT = args.results_dir, args.out
OUT.mkdir(parents=True, exist_ok=True)

def csv(path): return pd.read_csv(RESULTS/path)
def cfg(path): return json.loads((RESULTS/path).read_text())
def compare(d,a,b,keys,tag):
    x=a.merge(b,on=keys,suffixes=('_raw','_centered'),validate='one_to_one'); assert len(x)==len(a)==len(b)
    x['reduction']=1-x.mse_centered/x.mse_raw
    out=[]
    for key,g in x.groupby([k for k in keys if k!='seed']):
        q=np.log(g.mse_centered/g.mse_raw); n=len(q); h=t.ppf(.975,n-1)*q.std(ddof=1)/np.sqrt(n) if n>1 else np.nan
        out.append(dict(dataset=d,comparison=tag,**dict(zip([k for k in keys if k!='seed'],key if isinstance(key,tuple) else (key,))),n=n,raw_mean=g.mse_raw.mean(),centered_mean=g.mse_centered.mean(),ratio_of_means_reduction=1-g.mse_centered.mean()/g.mse_raw.mean(),wins=int((g.reduction>0).sum()),min_seed_reduction=g.reduction.min(),max_seed_reduction=g.reduction.max(),geometric_ratio=np.exp(q.mean()),ratio_ci_low=np.exp(q.mean()-h),ratio_ci_high=np.exp(q.mean()+h)))
    return out
paired=[]; checks=[]; fidelity=[]; sample=[]; all_confirm=[]; all_final=[]; latency=[]; author=[]; sources=[]
for d in ['avazu','criteo']:
    name='confirm_'+d; folder=Path(d)/'confirmatory'; c=cfg(folder/'config.json'); a=csv(folder/'results.csv'); all_confirm.append(a.assign(dataset=d)); assert len(a)==780
    for f,k in [('confirm.py','source_sha256'),('benchmark_v4.py','base_sha256')]:
        sources.append(dict(run=name,file=f,sha256=c[k]))
    check=dict(dataset=d,phase='confirm',records=len(a),audits_pass=int((a.audit_pass==True).sum()),audits_fail=int((a.audit_pass==False).sum()),max_serving_error=a.serving_error.max()); checks.append(check)
    for m,n,tag in [('raw_full','centered_full','analytical'),('joint_raw_full','joint_centered_full','joint'),('kl_raw_full','kl_centered_full','KL')]:
        paired+=compare(d,a[a.method==m],a[a.method==n],['seed','rank','cal_n'],tag)
    teacher=a[a.method=='teacher'][['seed','auc','logloss']]; q=a[a.method=='centered_full'].merge(teacher,on='seed',suffixes=('','_teacher')); q['auc_delta']=q.auc-q.auc_teacher;q['logloss_delta']=q.logloss-q.logloss_teacher;q['pass_quality']=(q.auc_delta>=-.001)&(q.logloss_delta<=.001); fidelity.append(q.assign(dataset=d))
    for r in [1,2,4]:
        g=a[a['rank']==r].groupby(['method','cal_n']).mse.mean(); raw=g['raw_full',80000]; eligible=g.loc['centered_full']; k=int(eligible[eligible<=raw].index.min()); sample.append(dict(dataset=d,rank=r,reference_n=80000,reference_mse=raw,matching_n=k,matching_mse=eligible[k],factor=80000/k))
    lat=csv(folder/'latency.csv');latency.append(lat.assign(dataset=d))
    name='final_'+d
    for phase in ['ridge_d8','sensitivity_d8','sensitivity_d16','sensitivity_d32']:
        folder=Path(d)/('ridge' if phase=='ridge_d8' else 'sensitivity/d'+phase.removeprefix('sensitivity_d')); b=csv(folder/'results.csv'); c2=cfg(folder/'config.json'); all_final.append(b.assign(dataset=d,phase=phase)); assert c2['input_sha256']==c['input_sha256']
        for f,k in [('final.py','source_sha256'),('confirm.py','confirm_sha256'),('benchmark_v4.py','base_sha256')]:
            if phase=='ridge_d8':sources.append(dict(run=name,file=f,sha256=c2[k]))
        checks.append(dict(dataset=d,phase=phase,records=len(b),audits_pass=int((b.audit_pass==True).sum()),audits_fail=int((b.audit_pass==False).sum()),max_serving_error=b.serving_error.max()))
        if phase=='ridge_d8':
            s=b[b.selected==True]; paired+=compare(d,s[s.method=='raw_ridge'],s[s.method=='centered_ridge'],['seed','rank','cal_n'],'ridge')
        else:paired+=compare(d,b[b.method=='raw_full'],b[b.method=='centered_full'],['seed','rank','cal_n','dim'],'sensitivity')
for x in ['author_check_criteo','author_native_criteo']:
    z=csv(Path('yahoo')/('compatibility' if x=='author_check_criteo' else 'native')/'results.csv')
    checks.append(dict(dataset='criteo',phase=x,records=len(z),audits_pass=int((z.get('audit_pass',pd.Series(dtype=bool))==True).sum()),audits_fail=int((z.get('audit_pass',pd.Series(dtype=bool))==False).sum())))
P=pd.DataFrame(paired);P.to_csv(OUT/'paired.csv',index=False);pd.DataFrame(checks).to_csv(OUT/'checks.csv',index=False);pd.DataFrame(sources).to_csv(OUT/'source_hashes.csv',index=False);pd.DataFrame(sample).to_csv(OUT/'sample_efficiency.csv',index=False)
A=pd.concat(all_confirm,ignore_index=True);F=pd.concat(all_final,ignore_index=True);L=pd.concat(latency,ignore_index=True);Q=pd.concat(fidelity,ignore_index=True);Q.to_csv(OUT/'quality_by_seed.csv',index=False)
A.groupby(['dataset','method','rank','cal_n'])[['mse','auc','logloss','kl']].agg(['mean','std']).to_csv(OUT/'confirm_summary.csv');F[F.selected==True].groupby(['dataset','phase','method','rank','cal_n'])[['mse','auc','logloss','standalone_seconds']].agg(['mean','std']).to_csv(OUT/'followup_summary.csv');L.groupby(['dataset','device','dtype','batch','method','rank'])[['median_us','p95_us','precision_max_abs']].mean().to_csv(OUT/'latency_summary.csv')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(2,3,figsize=(10,5.5),sharex=True)
for ax,(d,r) in zip(axs.flat,[(d,r) for d in ['avazu','criteo'] for r in [1,2,4]]):
    for m,label,style in [('raw_full','Raw full','--'),('centered_full','Centered full','-'),('centered_cov','Centered covariance',':'),('joint_raw_full','Raw joint','-.')]:
        g=A[(A.dataset==d)&(A['rank']==r)&(A.method==m)].groupby('cal_n').mse.agg(['mean','std']);ax.plot(g.index,g['mean'],style,marker='o',ms=3,label=label)
    ax.set(xscale='log',yscale='log',title=f'{d.title()}, rank {r}');ax.grid(alpha=.15)
for ax in axs[:,0]:ax.set_ylabel('Held-out logit MSE')
for ax in axs[-1,:]:ax.set_xlabel('Calibration fit rows')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False);fig.tight_layout(rect=(0,0,1,.91));fig.savefig(OUT/'calibration.png',dpi=180);plt.close(fig)
print(pd.DataFrame(checks).to_string(index=False));print(P[(P.comparison=='analytical')&(P.cal_n==80000)].to_string(index=False)); print(pd.DataFrame(sample).to_string(index=False)); print(Q[Q.cal_n==80000].groupby(['dataset','rank']).pass_quality.agg(['sum','count']))
# Time to raw joint best validation MSE + 5%; includes common preparation costs.
# Elapsed times include validation computations; feature extraction is shared over max sample.
convergence=[]
for d in ['avazu','criteo']:
    n='confirm_'+d; a=A[A.dataset==d]; tr=csv(Path(d)/'confirmatory'/'trace.csv')
    for (seed,r,k),g in tr[tr.method.str.startswith('joint_')].groupby(['seed','rank','cal_n']):
        target=1.05*g[g.method=='joint_raw_full'].val_mse.min()
        rec=dict(dataset=d,seed=seed,rank=r,cal_n=k,target=target)
        for mode in ['raw','centered']:
            hit=g[(g.method==f'joint_{mode}_full')&(g.val_mse<=target)].sort_values('epoch');base=a[(a.seed==seed)&(a['rank']==r)&(a.cal_n==k)&(a.method==f'{mode}_full')].iloc[0]
            prep=sum(base[x] for x in ['solve_seconds','fold_seconds','moment_seconds','shared_feature_extract_seconds'])
            rec[f'{mode}_epoch']=np.nan if hit.empty else int(hit.iloc[0].epoch)
            rec[f'{mode}_seconds']=np.nan if hit.empty else prep+hit.iloc[0].elapsed_seconds
        rec['speedup']=rec['raw_seconds']/rec['centered_seconds'];convergence.append(rec)
C=pd.DataFrame(convergence);C.to_csv(OUT/'convergence_by_seed.csv',index=False)
C.groupby(['dataset','rank','cal_n'])[['raw_epoch','centered_epoch','raw_seconds','centered_seconds','speedup']].median().to_csv(OUT/'convergence_summary.csv')
print(C[C['rank']==1].groupby(['dataset','cal_n'])[['raw_epoch','centered_epoch','speedup']].median().to_string())
