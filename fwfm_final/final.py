"""Ridge compensation and embedding sensitivity experiments."""
import argparse,copy,json,time,platform
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fwfm_confirmatory"))
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from confirm import load,groups,student_from,evaluate,predict,features,sha,sync,Pruned,FrozenServe
from benchmark_v4 import FM,fit,coeff,batches,metrics

def ridge(z,g,lam,sweeps,tol=1e-6):
    # min ||Z - 1 b - A B||_F^2 + lam ||B||_F^2, intercept unpenalized.
    # Block coordinate descent; B stored for all pairwise features.
    r=z.copy(); b=np.zeros(z.shape[1]); B=[np.zeros((len(ids),z.shape[1])) for ids,_,_,_ in g]; scale=max(np.linalg.norm(z),1e-30); hist=[]
    for _ in range(sweeps):
        shift=r.mean(0); b+=shift;r-=shift; step=np.linalg.norm(shift)*np.sqrt(len(z))
        for k,(_,inv,c,H) in enumerate(g):
            delta=(H@r-lam*B[k])/(c[:,None]+lam);B[k]+=delta;d=delta[inv];r-=d;step+=np.linalg.norm(d)
        hist.append(float(step/scale))
        if hist[-1]<tol:break
    # Include the ridge penalty in the reduced Gram matrix.
    G=r.T@r
    for beta in B:G+=lam*(beta.T@beta)
    G/=len(z); violation=max([float(np.linalg.norm(r.mean(0))*np.sqrt(len(z))/scale)]+[float(np.linalg.norm(H@r-lam*beta)/scale) for (_,_,_,H),beta in zip(g,B)])
    return G,b,B,hist,violation

def train_trace(X,Y,split,a,seed,dev,rank):
    torch.manual_seed(seed);tr,va,_=split;m=FM(a.nvoc,X.shape[1],a.dim,rank).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=a.wd);best=float('inf');hist=[];state=None;best_ep=0;sync(dev);start=time.perf_counter()
    for ep in range(1,a.epochs+1):
        m.train();total=0.
        for ids in torch.randperm(tr).split(a.batch):
            opt.zero_grad();p=m(X[ids].to(dev));loss=torch.nn.functional.binary_cross_entropy_with_logits(p,Y[ids].to(dev));loss.backward();opt.step();total+=float(loss.detach())*len(ids)
        m.eval();val=metrics(Y[tr:va].numpy(),predict(m,X[tr:va],a,dev));hist.append(dict(epoch=ep,train_logloss=total/tr,**val))
        if val['logloss']<best:best=val['logloss'];best_ep=ep;state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
        elif ep-best_ep>=a.patience:break
    m.load_state_dict(state);sync(dev);return m,best_ep,time.perf_counter()-start,hist

def moments(v,i,j,centered,kind):
    mu=v.mean(0);u=v-mu if centered else v;C=np.einsum('bmd,bme->mde',u,u)/len(u);rms=np.sqrt(np.maximum(np.trace(C,axis1=1,axis2=2),0));floor=max(1e-8,.05*np.median(np.sqrt(np.mean((v*v).sum(-1),0))));rms=np.maximum(rms,floor);s=rms[i]*rms[j]
    if kind=='cov':obj=np.einsum('pab,pab->p',C[i],C[j])/s**2;z=None
    else:
        z=np.column_stack([np.einsum('bd,bd->b',u[:,ii],u[:,jj]) for ii,jj in zip(i,j)])
        obj=None if kind=='ridge' else z.T@z/len(z)/np.outer(s,s)
    return mu,rms,s,z,obj

def author_check(model,teacher,x,a,dev,rank,pruned=None):
    # Compare upstream logits using transferred parameters.
    from src.torchfm.model.fwfm import FieldWeightedFactorizationMachineModel,PrunedFieldWeightedFactorizationMachineModel
    from src.torchfm.model.low_rank_fwfm import LowRankFieldWeightedFactorizationMachineModel
    m=x.shape[1];t=teacher if pruned is not None else model
    if pruned is not None:o=PrunedFieldWeightedFactorizationMachineModel(a.nvoc-1,a.dim,m,pruned)
    elif rank:o=LowRankFieldWeightedFactorizationMachineModel(a.nvoc-1,a.dim,m,rank)
    else:o=FieldWeightedFactorizationMachineModel(a.nvoc-1,a.dim,m)
    o=o.to(dev)
    with torch.no_grad():
        o.embeddings.weight.copy_(t.e.weight);o.bias.weight.copy_(t.l.weight);o.w0.copy_(t.b.reshape(1))
        if rank and pruned is None:o.U.copy_(t.a.T);o.diag_e.copy_(t.s)
        else:o.parametrizations.field_inter_weights.original.copy_(t.matrix())
        o.eval();q=x[:min(1024,len(x))].to(dev);p=o((q,))[0].reshape(-1);ref=model(q).reshape(-1);return float((p-ref).abs().max())

def fit_one(teacher,xcal,val,test,yt,t,tval,w,i,j,a,dev,seed,rank,method,lam=None):
    # Time feature extraction, moment estimation, fitting and folding.
    sync(dev);start=time.perf_counter();v=features(teacher,xcal,a,dev,i,j);sync(dev);extract=time.perf_counter()-start
    centered=method.startswith('centered');kind='ridge' if 'ridge' in method else 'cov' if 'cov' in method else 'full';mu,rms,scale,z,obj=moments(v,i,j,centered,kind);hist=[];violation=None;B=None
    if kind=='ridge':
        g=groups(xcal.numpy());G,b,B,hist,violation=ridge(z,g,lam,a.sweeps);obj=G/np.outer(scale,scale)
    cap=8*max(1.,float(np.sqrt(np.max(abs(w)))));loss,f,sg,converged,nit=fit(w*scale,len(rms),i,j,rank,obj,seed,a.steps,cap*rms);f=f/rms[:,None];err=w-coeff(f,sg,i,j);extra=None
    if B is not None:extra=[(ids,(beta@err)[:,None]) for (ids,_,_,_),beta in zip(g,B)]
    s=student_from(teacher,a,dev,f,sg,mu if centered else None,err,extra)
    if B is not None:
        with torch.no_grad():s.b.add_(float(b@err))
    sync(dev);elapsed=time.perf_counter()-start
    # Check folded logits against the analytical expression.
    vv=features(teacher,test[:1024],a,dev,i,j);u=vv-mu if centered else vv;zz=np.column_stack([np.einsum('bd,bd->b',u[:,ii],u[:,jj]) for ii,jj in zip(i,j)]);expected=t[:len(vv)]-zz@err
    if B is not None:
        expected+=float(b@err);xx=test[:len(vv)].numpy()
        for j0,(ids,cor) in enumerate(extra):
            ix=np.searchsorted(ids,xx[:,j0]);safe=np.minimum(ix,len(ids)-1);ok=(ix<len(ids))&(ids[safe]==xx[:,j0]);expected[ok]+=cor[safe[ok],0]
    fold_error=float(np.max(abs(predict(s,test[:len(vv)],a,dev)-expected)));vpred=predict(s,val,a,dev);res=evaluate(s,test,yt,t,a,dev);res['audit_pass']=bool(res['audit_pass'] and fold_error<=2e-4)
    if not res['audit_pass']:
        for k in ['mse','kl','auc','logloss']:res.pop(k,None)
    row=dict(method=method,rank=rank,cal_n=len(xcal),lam=lam,standalone_seconds=elapsed,feature_seconds=extract,fold_error=fold_error,solver_converged=bool(converged),solver_iterations=int(nit),cap_active=bool(np.max(abs(f))>=.999*cap),ridge_sweeps=len(hist),ridge_last_step=hist[-1] if hist else None,ridge_violation=violation,val_mse=float(np.mean((vpred-tval)**2)),**res)
    if a.author:row['author_max_abs']=author_check(s,teacher,test,a,dev,rank)
    return row,s

def main():
    p=argparse.ArgumentParser();p.add_argument('--data');p.add_argument('--format',choices=['avazu','criteo'],default='avazu');p.add_argument('--synthetic',action='store_true');p.add_argument('--rows',type=int,default=2000000);p.add_argument('--dim',type=int,default=8);p.add_argument('--min-count',type=int,default=5);p.add_argument('--max-vocab',type=int,default=200000);p.add_argument('--batch',type=int,default=2048);p.add_argument('--epochs',type=int,default=20);p.add_argument('--patience',type=int,default=4);p.add_argument('--lr',type=float,default=.003);p.add_argument('--wd',type=float,default=.001);p.add_argument('--steps',type=int,default=1500);p.add_argument('--ranks',type=int,nargs='+',default=[1,2,4]);p.add_argument('--seeds',type=int,nargs='+',default=[41,42,43,44,45]);p.add_argument('--device',default='cuda');p.add_argument('--out',required=True);p.add_argument('--cal-sizes',type=int,nargs='+',default=[1000,10000]);p.add_argument('--lambdas',type=float,nargs='+',default=[1.,10.,100.]);p.add_argument('--sweeps',type=int,default=50);p.add_argument('--no-ridge',action='store_true');p.add_argument('--teacher-dir');p.add_argument('--author',action='store_true');p.add_argument('--threads',type=int,default=4);a=p.parse_args();torch.set_num_threads(a.threads);dev=torch.device(a.device);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);X,Y,split=load(a);tr,va,ca=split;i,j=np.triu_indices(X.shape[1],1);test=X[ca:];yt=Y[ca:].numpy();manifest=dict(vars(a),input_sha256=None if a.synthetic else sha(a.data),source_sha256=sha(__file__),confirm_sha256=sha(Path(__file__).resolve().parents[1]/'fwfm_confirmatory'/'confirm.py'),base_sha256=sha(Path(__file__).resolve().parents[1]/'fwfm_confirmatory'/'benchmark_v4.py'),split=split,torch=str(torch.__version__),platform=platform.platform());cfg=out/'config.json';encoded=json.dumps(manifest,sort_keys=True,indent=2)
    if cfg.exists() and cfg.read_text()!=encoded:raise RuntimeError('Use a fresh output directory for changed configuration')
    cfg.write_text(encoded);rows=[];traces=[]
    for seed in a.seeds:
        pool=np.random.default_rng(20261127+seed).permutation(np.arange(va,ca));nval=max(1,int(.1*len(pool)));val=X[pool[:nval]];ix=pool[nval:];path=out/f'teacher_{seed}.pt';source=Path(a.teacher_dir)/path.name if a.teacher_dir else None
        if source:
            orig=json.loads((source.parent/'config.json').read_text());
            if orig.get('source_sha256')!=manifest['confirm_sha256']:raise RuntimeError('Original confirm.py hash differs')
            if tuple(orig.get('split',[]))!=tuple(split):raise RuntimeError('Teacher partition differs')
            checks=['input_sha256','dim','batch','lr','wd','epochs','patience','min_count','max_vocab','nvoc','counts','base_sha256'];
            for k in checks:
                if orig.get(k)!=manifest.get(k):raise RuntimeError(f'Teacher configuration mismatch: {k}')
            ck=torch.load(source,map_location='cpu',weights_only=True);teacher=FM(a.nvoc,X.shape[1],a.dim).to(dev);teacher.load_state_dict(ck['state']);teacher.eval();ep=ck['epoch'];secs=ck['seconds'];hist=[]
        else:
            teacher,ep,secs,hist=train_trace(X,Y,split,a,seed,dev,0);torch.save(dict(state={k:v.cpu() for k,v in teacher.state_dict().items()},epoch=ep,seconds=secs),path)
        traces.extend(dict(seed=seed,**r) for r in hist);t=predict(teacher,test,a,dev);tval=predict(teacher,val,a,dev);w=teacher.matrix().detach().cpu().double().numpy()[i,j];tag=dict(seed=seed,dim=a.dim,lr=a.lr,wd=a.wd);row=dict(**tag,method='teacher',rank=len(a.counts),cal_n=0,epoch=ep,train_seconds=secs,**metrics(yt,t));
        if a.author:row['author_max_abs']=author_check(teacher,teacher,test,a,dev,0)
        rows.append(row);print('teacher',seed,ep,row['auc'],flush=True)
        for rank in a.ranks:
            pm=Pruned(teacher,len(a.counts)*rank+rank).eval();pr=predict(pm,test,a,dev);row=dict(**tag,method='pruned',rank=rank,cal_n=0,mse=float(np.mean((pr-t)**2)),**metrics(yt,pr))
            if a.author:row['author_max_abs']=author_check(pm,teacher,test,a,dev,0,len(a.counts)*rank+rank)
            rows.append(row);del pm
            for k in sorted(set(min(k,len(ix)) for k in a.cal_sizes)):
                xcal=X[ix[:k]];ridge_candidates=[]
                for method in ['raw_full','centered_full','centered_cov']+([] if a.no_ridge else ['raw_ridge','centered_ridge']):
                    candidates=[]
                    for lam in a.lambdas if 'ridge' in method else [None]:
                        print('fit',seed,rank,k,method,lam,flush=True);row,s=fit_one(teacher,xcal,val,test,yt,t,tval,w,i,j,a,dev,seed,rank,method,lam);row.update(tag);row['selected']=False;rows.append(row);candidates.append(row);del s
                    valid=[r for r in candidates if np.isfinite(r['val_mse'])]
                    if valid:min(valid,key=lambda r:r['val_mse'])['selected']=True
                pd.DataFrame(rows).to_csv(out/'results.csv',index=False);pd.DataFrame(traces).to_csv(out/'teacher_trace.csv',index=False)
    print('finished',len(rows),'records',flush=True)
if __name__=='__main__':main()
