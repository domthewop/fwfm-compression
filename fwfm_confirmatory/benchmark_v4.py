"""Categorical FwFM training and post-training compression.
Accepts Avazu CSV or headerless Criteo TSV in source row order.
"""
import argparse,copy,json,os,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score,log_loss

def read(args):
    if args.synthetic:
        g=np.random.default_rng(81); n=args.rows; x=g.integers(0,50,(n,10)); y=g.binomial(1,1/(1+np.exp(-(0.6*(x[:,0]%3==x[:,1]%3)-1.5+.7*(x[:,2]%2==0))))); df=pd.DataFrame(x); df['click']=y; label='click'
    elif args.format=='criteo':
        df=pd.read_csv(args.data,sep='\t',header=None,nrows=args.rows,dtype=str); label=0
    else:
        df=pd.read_csv(args.data,nrows=args.rows,dtype=str); label='click' if 'click' in df else 'label'; df=df.drop(columns=['id'],errors='ignore')
    y=pd.to_numeric(df.pop(label)).to_numpy(np.float32); assert np.isin(y,[0,1]).all(); n=len(y); a,b,c=map(int,[.65*n,.75*n,.85*n]); assert a>0 and c<n
    # Encode all fields as categories using training-set vocabularies.
    args.field_names=[str(x) for x in df.columns]; X=np.empty(df.shape,dtype=np.int32); offset=0; counts=[]
    for j,col in enumerate(df):
        s=df[col].fillna('__MISSING__').astype(str); vc=s.iloc[:a].value_counts(); keys=vc[vc>=args.min_count].head(args.max_vocab).index; lookup=pd.Series(np.arange(1,len(keys)+1),index=keys); X[:,j]=s.map(lookup).fillna(0).to_numpy(np.int32)+offset; counts.append(len(keys)+1); offset+=counts[-1]
    return X,y,counts,(a,b,c)

class FM(nn.Module):
    def __init__(self,n,m,d,rank=0):
        super().__init__(); self.e=nn.Embedding(n,d); self.l=nn.Embedding(n,1); self.b=nn.Parameter(torch.zeros(())); self.rank=rank
        nn.init.normal_(self.e.weight,std=.1); nn.init.zeros_(self.l.weight)
        if rank:
            self.a=nn.Parameter(torch.randn(m,rank)*.2); self.s=nn.Parameter(torch.ones(rank)); self.s.data[1::2]=-1
        else:self.r=nn.Parameter(torch.ones(m,m)*.5+torch.randn(m,m)*.05)
    def matrix(self):
        r=(self.a*self.s)@self.a.T if self.rank else (self.r+self.r.T)/2
        return r-torch.diag_embed(r.diagonal())
    def forward(self,x):
        v=self.e(x); base=self.l(x).sum((1,2))+self.b
        if self.rank:
            q=torch.einsum('bmd,mr->brd',v,self.a); dia=(self.a.square()*self.s).sum(1)
            return base+((q.square().sum(-1)*self.s).sum(-1)-(v.square().sum(-1)*dia).sum(-1))*.5
        return base+.5*torch.einsum('bmd,mn,bnd->b',v,self.matrix(),v)

def batches(lo,hi,bs):
    for a in range(lo,hi,bs):yield slice(a,min(a+bs,hi))

def metrics(y,t):
    return dict(auc=float(roc_auc_score(y,t)),logloss=float(np.mean(np.logaddexp(0,t)-y*t)))

def train(X,Y,split,args,rank,seed,dev):
    torch.manual_seed(seed); a,b,c=split; model=FM(args.nvoc,X.shape[1],args.dim,rank).to(dev); opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.wd); best=float('inf'); state=None; best_ep=0; start=time.perf_counter()
    for ep in range(args.epochs):
        model.train(); order=torch.randperm(a); 
        for idx in order.split(args.batch):
            x=X[idx].to(dev); y=Y[idx].to(dev); opt.zero_grad(); loss=F.binary_cross_entropy_with_logits(model(x),y); loss.backward();opt.step()
        model.eval(); pred=[]
        with torch.no_grad():
            for sl in batches(a,b,args.batch):pred.append(model(X[sl].to(dev)).cpu())
        val=metrics(Y[a:b].numpy(),torch.cat(pred).numpy())['logloss']
        if val<best:best=val;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};best_ep=ep+1
        elif ep+1-best_ep>=args.patience:break
    model.load_state_dict(state);model.eval();return model,best_ep,time.perf_counter()-start

def coeff(a,s,i,j):return (a[i]*a[j]*s).sum(1)
def fit(w,m,i,j,rank,objective,seed,steps,limit):
    # Multiple signatures and initializations; objective is diagonal weights or full Gram.
    # Nuclear-norm approximation uses smoothed absolute eigenvalues.
    rng=np.random.default_rng(seed); mat=np.zeros((m,m));mat[i,j]=mat[j,i]=w; vals,vecs=np.linalg.eigh(mat); k=np.argsort(abs(vals))[-rank:]; starts=[(vecs[:,k]*np.sqrt(abs(vals[k])),np.where(vals[k]>=0,1.,-1.))]
    for signs in [np.ones(rank),np.where(np.arange(rank)%2, -1.,1.),-np.ones(rank)]:starts.append((rng.normal(0,.2,(m,rank)),signs))
    best=None
    bound=np.broadcast_to(np.asarray(limit)[:,None],(m,rank)).ravel()
    bounds=list(zip(-bound,bound))
    for a0,s in starts:
        def f(flat):
            a=flat.reshape(m,rank); e=coeff(a,s,i,j)-w
            if isinstance(objective,str):
                E=np.zeros((m,m));E[i,j]=E[j,i]=e; l,u=np.linalg.eigh(E); sm=np.sqrt(l*l+1e-10); val=sm.sum(); g=2*((u*(l/sm))@u.T)[i,j]
            else:
                ge=objective*e if objective.ndim==1 else objective@e;val=e@ge;g=2*ge
            G=np.zeros((m,m));G[i,j]=G[j,i]=g;return float(val),((G@a)*s).ravel()
        q=minimize(f,np.clip(a0.ravel(),-bound,bound),jac=True,method='L-BFGS-B',bounds=bounds,options=dict(maxiter=steps,ftol=1e-12,gtol=1e-9));
        if best is None or q.fun<best[0]:best=(q.fun,q.x.reshape(m,rank),s,q.success,q.nit)
    return best


def refine_distillation(student, teacher_model, X, Y, split, args, dev, yt, teacher_test, method, seed, rank, initial_solve_seconds):
    """Freeze embeddings and signs; fit existing linear table/intercept and optionally factors.
    Calibration MSE selects checkpoint. Test is used only for reporting.
    """
    _,b,c=split; n=len(Y)
    with torch.no_grad():
        targets=torch.cat([teacher_model(X[sl].to(dev)).detach() for sl in batches(b,c,args.batch)])
    student.e.weight.requires_grad_(False)
    student.s.requires_grad_(False)
    student.a.requires_grad_(method!='linear_only')
    trainable=[q for q in student.parameters() if q.requires_grad]
    opt=torch.optim.Adam(trainable,lr=args.distill_lr)
    def cal_mse():
        with torch.no_grad():
            return sum(float((student(X[sl].to(dev))-targets[sl.start-b:sl.stop-b]).square().sum()) for sl in batches(b,c,args.batch))/(c-b)
    if dev.type=='cuda':torch.cuda.synchronize()
    start=time.perf_counter()
    initial=cal_mse(); best=initial; best_ep=0
    state=[q.detach().clone() for q in trainable]
    gen=torch.Generator().manual_seed(seed+10000+rank)
    for ep in range(args.distill_epochs):
        for idx in (torch.randperm(c-b,generator=gen)+b).split(args.batch):
            pred=student(X[idx].to(dev)); target=targets[(idx-b).to(dev)]
            opt.zero_grad(); loss=(pred-target).square().mean();loss.backward();opt.step()
            if student.a.requires_grad:
                with torch.no_grad():student.a.clamp_(-args._physical_cap,args._physical_cap)
        value=cal_mse()
        if np.isfinite(value) and value<best:
            best=value;best_ep=ep+1;state=[q.detach().clone() for q in trainable]
    with torch.no_grad():
        for q,value in zip(trainable,state):q.copy_(value)
    if dev.type=='cuda':torch.cuda.synchronize()
    secs=time.perf_counter()-start
    with torch.no_grad():
        actual=np.concatenate([student(X[sl].to(dev)).cpu().numpy() for sl in batches(c,n,args.batch)]).astype(np.float64)
    teacher64=teacher_test.astype(np.float64)
    # Compare serving logits with dense FP64 reconstruction.
    with torch.no_grad():
        matrix=student.matrix().double()
        discrepancy=0.
        for sl in batches(c,n,args.batch):
            x=X[sl].to(dev);v=student.e(x).double()
            # use FP64 factors to form matrix, avoiding FP32 cancellation in matrix()
            a=student.a.double();sgn=student.s.double();rr=(a*sgn)@a.T;rr=rr-torch.diag_embed(rr.diagonal())
            ref=student.l(x).double().sum((1,2))+student.b.double()+.5*torch.einsum('bmd,mn,bnd->b',v,rr,v)
            discrepancy=max(discrepancy,float((student(x).double()-ref).abs().max()))
    ok=bool(np.isfinite(actual).all() and discrepancy<=2e-4)
    row=dict(seed=seed,rank=rank,method=method,refine_seconds=secs,initial_solve_seconds=initial_solve_seconds,
             distill_initial_cal_mse=initial,distill_best_cal_mse=best,distill_best_epoch=best_ep,
             serving_max_abs=discrepancy,serving_tolerance=2e-4,audit_pass=ok)
    if ok:
        kl=np.mean(np.logaddexp(0,actual)-np.logaddexp(0,teacher64)-(1/(1+np.exp(-np.clip(teacher64,-500,500))))*(actual-teacher64))
        row.update(**metrics(yt,actual),mse=float(np.mean((teacher64-actual)**2)),kl=float(kl))
    else:print('AUDIT FAIL',json.dumps(row),flush=True)
    return row

def run_seed(X,Y,split,args,seed,dev,out):
    print("training seed",seed,flush=True)
    model,ep,train_sec=train(X,Y,split,args,0,seed,dev); a,b,c=split; n,m=X.shape;i,j=np.triu_indices(m,1); ti=torch.tensor(i,device=dev);tj=torch.tensor(j,device=dev);p=len(i);r=model.matrix().detach().cpu().numpy().astype(float); w=r[i,j]; mu=torch.zeros(m,args.dim,device=dev,dtype=torch.float64); t=time.perf_counter()
    with torch.no_grad():
        for sl in batches(b,c,args.batch):mu+=model.e(X[sl].to(dev)).double().sum(0)
        mu/=(c-b);C=torch.zeros(m,args.dim,args.dim,device=dev,dtype=torch.float64);rawC=C.clone();G=torch.zeros(p,p,device=dev,dtype=torch.float64);Gc=G.clone();
        for sl in batches(b,c,args.batch):
            v=model.e(X[sl].to(dev)).double();u=v-mu;C+=torch.einsum('bmd,bme->mde',u,u);rawC+=torch.einsum('bmd,bme->mde',v,v);z=(v[:,ti]*v[:,tj]).sum(-1);zc=(u[:,ti]*u[:,tj]).sum(-1);G+=z.T@z;Gc+=zc.T@zc
        C/=(c-b);rawC/=(c-b);G/=(c-b);Gc/=(c-b)
    if dev.type=='cuda':torch.cuda.synchronize()
    moment_sec=time.perf_counter()-t; C=C.cpu().numpy();rawC=rawC.cpu().numpy();G=G.cpu().numpy();Gc=Gc.cpu().numpy();means=mu.cpu().numpy(); rows=[];teacher=[];ztest=[];zctest=[]
    # Stream test predictions in manageable batches; retain pair features for evaluation.
    with torch.no_grad():
        for sl in batches(c,n,args.batch):
            x=X[sl].to(dev);v=model.e(x).double();u=v-mu;teacher.append(model(x).cpu().numpy());ztest.append((v[:,ti]*v[:,tj]).sum(-1).cpu().numpy());zctest.append((u[:,ti]*u[:,tj]).sum(-1).cpu().numpy())
    teacher=np.concatenate(teacher);zt=np.concatenate(ztest);zct=np.concatenate(zctest);yt=Y[c:].numpy();tm=metrics(yt,teacher); rows.append(dict(seed=seed,method='teacher',rank=m,**tm,mse=0.,kl=0.,train_seconds=train_sec,epochs=ep,moment_seconds=moment_sec))
    for name,z0 in [('raw_zero',zt),('centered_zero',zct)]:
        delta=z0@w;pred=teacher-delta;rows.append(dict(seed=seed,rank=0,method=name,**metrics(yt,pred),mse=float(np.mean(delta**2))))
    raw_rms=np.sqrt(np.maximum(np.trace(rawC,axis1=1,axis2=2),0.))
    centered_rms=np.sqrt(np.maximum(np.trace(C,axis1=1,axis2=2),0.))
    # Stabilize the coordinate transform using a reference that does not vanish
    # when a field is constant in the calibration sample.
    reference=float(np.median(raw_rms[raw_rms>0])) if np.any(raw_rms>0) else 1.
    floor=max(1e-8,args.scale_floor_rel*reference)
    cap=args.factor_cap*max(1.,float(np.sqrt(np.max(np.abs(w)))))
    diagnostics=[]
    for field in range(m):
        lo=sum(args.counts[:field])
        diagnostics.append(dict(seed=seed,field=args.field_names[field],raw_rms=float(raw_rms[field]),centered_rms=float(centered_rms[field]),scale_floor=floor,centered_floor_applied=bool(centered_rms[field]<floor),train_unique=int(X[:a,field].unique().numel()),cal_unique=int(X[b:c,field].unique().numel()),test_unique=int(X[c:,field].unique().numel()),cal_oov=float((X[b:c,field]==lo).float().mean()),test_oov=float((X[c:,field]==lo).float().mean()),physical_factor_cap=cap))
    pd.DataFrame(diagnostics).to_csv(out/f'field_diagnostics_{seed}.csv',index=False)
    print("field scale floor",floor,"physical factor cap",cap,"floored fields",[x['field'] for x in diagnostics if x['centered_floor_applied']],flush=True)
    for rank in args.ranks:
        if rank>=m:continue
        print("compression seed",seed,"rank",rank,flush=True)
        for centered in [False,True]:
            cov=C if centered else rawC;gram=Gc if centered else G;rms=np.maximum(centered_rms if centered else raw_rms,floor);scale=rms[i]*rms[j];wc=w*scale;gg=gram/np.outer(scale,scale);weights=np.einsum('pab,pab->p',cov[i],cov[j])/scale**2
            methods={'rms':np.ones(p),'cov':weights,'diag':np.diag(gg),'full':gg}
            if not centered:
                methods['raw_ls']=1/scale**2
                if args.nuclear:methods['nuclear']='nuclear'
            for method,obj in methods.items():
                start=time.perf_counter(); native=isinstance(obj,str); loss,aa,ss,ok,nit=fit(w if native else wc,m,i,j,rank,obj,seed,args.steps,np.full(m,cap) if native else cap*rms); sec=time.perf_counter()-start; factors=aa if native else aa/rms[:,None];hat=coeff(factors,ss,i,j);err=w-hat;delta=(zct if centered else zt)@err;pred=teacher-delta
                # Check FP64 algebra and FP32 serving logits separately.
                # Near-constant fields can cause cancellation in low-rank contractions.
                name=('centered_' if centered else 'raw_')+method
                audit=dict(seed=seed,rank=rank,method=name,solve_seconds=sec,converged=bool(ok),iterations=int(nit),moment_seconds=moment_sec,scale_floor=floor,physical_factor_cap=cap,cap_active=bool(np.max(np.abs(factors))>=.999*cap),max_abs_factor=float(np.max(np.abs(factors))),max_abs_coefficient=float(np.max(np.abs(hat))),ideal_mse=float(np.mean(delta**2)))
                h=np.zeros_like(means); const=0.; algebra_err=0.; algebra_tol=1e-8
                if centered:
                    E=np.zeros((m,m)); E[i,j]=E[j,i]=err; h=E@means
                    pair_means=np.einsum('pd,pd->p',means[i],means[j]); const=float(err@pair_means)
                    with torch.no_grad():
                        v=model.e(X[c:min(c+128,n)].to(dev)).cpu().double().numpy()
                    raw=zt[:len(v)]@err; linear=np.einsum('bmd,md->b',v,h)
                    direct=raw-linear+const; reference=delta[:len(v)]
                    algebra_err=float(np.max(np.abs(direct-reference)))
                    # Account for contraction magnitudes before cancellation.
                    audit_scale=(np.abs(zt[:len(v)])@np.abs(err)+np.einsum('bmd,md->b',np.abs(v),np.abs(E)@np.abs(means))+np.abs(err)@np.abs(pair_means)+np.abs(zct[:len(v)])@np.abs(err))
                    algebra_tol=float(min(2e-4,1e-8+8*np.finfo(np.float64).eps*(p+m*args.dim+1)*np.max(audit_scale)))
                audit.update(algebra_max_abs=algebra_err,algebra_tolerance=algebra_tol)
                if not (np.isfinite(algebra_err) and np.isfinite(algebra_tol) and algebra_err<=algebra_tol and np.isfinite(factors).all() and np.isfinite(pred).all()):
                    audit.update(audit_pass=False,audit_failure='algebra_or_nonfinite')
                    rows.append(audit); print('AUDIT FAIL',json.dumps(audit),flush=True); continue
                # Fold compensation into the categorical tables and evaluate held-out logits.
                with torch.no_grad():
                    student=FM(args.nvoc,m,args.dim,rank).to(dev);student.e.weight.copy_(model.e.weight);student.l.weight.copy_(model.l.weight);student.b.copy_(model.b-float(const));student.a.copy_(torch.as_tensor(factors,device=dev,dtype=student.a.dtype));student.s.copy_(torch.as_tensor(ss,device=dev,dtype=student.s.dtype));off=0
                    if centered:
                        for field,count in enumerate(args.counts):
                            sl=slice(off,off+count);student.l.weight[sl,0].add_(student.e.weight[sl]@torch.as_tensor(h[field],device=dev,dtype=student.e.weight.dtype));off+=count
                    actual=np.concatenate([student(X[sl].to(dev)).cpu().numpy() for sl in batches(c,n,args.batch)])
                serving_err=float(np.max(np.abs(actual-pred)))
                audit.update(serving_max_abs=serving_err,serving_tolerance=2e-4)
                if not (np.isfinite(actual).all() and np.isfinite(serving_err) and serving_err<=2e-4):
                    audit.update(audit_pass=False,audit_failure='serving_precision')
                    rows.append(audit); print('AUDIT FAIL',json.dumps(audit),flush=True); continue
                actual=actual.astype(np.float64); teacher64=teacher.astype(np.float64)
                kl=np.mean(np.logaddexp(0,actual)-np.logaddexp(0,teacher64)-(1/(1+np.exp(-np.clip(teacher64,-500,500))))*(actual-teacher64))
                audit.update(audit_pass=True,**metrics(yt,actual),mse=float(np.mean((teacher64-actual)**2)),kl=float(kl));rows.append(audit)
                if args.joint_distill and method=='full':
                    args._physical_cap=cap
                    # Copy the warm start for each refinement method.
                    if not centered:
                        rows.append(refine_distillation(copy.deepcopy(student),model,X,Y,split,args,dev,yt,teacher,'linear_only',seed,rank,sec))
                    rows.append(refine_distillation(copy.deepcopy(student),model,X,Y,split,args,dev,yt,teacher,'joint_centered' if centered else 'joint_raw',seed,rank,sec))
                del student
        if args.train_dplr:
            student,ep2,secs=train(X,Y,split,args,rank,seed,dev);pred=[]
            with torch.no_grad():
                for sl in batches(c,n,args.batch):pred.append(student(X[sl].to(dev)).cpu().numpy())
            pred=np.concatenate(pred);rows.append(dict(seed=seed,rank=rank,method='dplr_supervised',**metrics(yt,pred),mse=float(np.mean((teacher-pred)**2)),train_seconds=secs,epochs=ep2))
    pd.DataFrame(rows).to_csv(out/f'seed_{seed}.csv',index=False);print('seed',seed,'teacher',tm,'rows',len(rows),flush=True);return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--data');p.add_argument('--format',choices=['avazu','criteo'],default='avazu');p.add_argument('--synthetic',action='store_true');p.add_argument('--rows',type=int,default=200000);p.add_argument('--dim',type=int,default=8);p.add_argument('--min-count',type=int,default=5);p.add_argument('--max-vocab',type=int,default=200000);p.add_argument('--batch',type=int,default=1024);p.add_argument('--epochs',type=int,default=15);p.add_argument('--patience',type=int,default=3);p.add_argument('--lr',type=float,default=.003);p.add_argument('--wd',type=float,default=.001);p.add_argument('--steps',type=int,default=500);p.add_argument('--ranks',type=int,nargs='+',default=[2,4,8]);p.add_argument('--seeds',type=int,nargs='+',default=[41,42,43]);p.add_argument('--device',default='auto');p.add_argument('--out',default='results');p.add_argument('--train-dplr',action='store_true');p.add_argument('--nuclear',action='store_true');p.add_argument('--scale-floor-rel',type=float,default=.05);p.add_argument('--factor-cap',type=float,default=8.);p.add_argument('--joint-distill',action='store_true');p.add_argument('--distill-epochs',type=int,default=10);p.add_argument('--distill-lr',type=float,default=.003);args=p.parse_args();assert args.scale_floor_rel>0 and args.factor_cap>0;torch.set_num_threads(min(4,os.cpu_count() or 1));dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else torch.device(args.device);X,Y,counts,split=read(args);args.nvoc=sum(counts);args.counts=counts;out=Path(args.out);out.mkdir(parents=True,exist_ok=True);(out/'config.json').write_text(json.dumps(dict(vars(args),device_used=str(dev),rows_actual=len(Y),split=split,fields=X.shape[1],click_rate=float(Y.mean()),torch_version=torch.__version__),indent=2));X=torch.from_numpy(X).long();Y=torch.from_numpy(Y);rows=[]
    for seed in args.seeds:rows.extend(run_seed(X,Y,split,args,seed,dev,out))
    pd.DataFrame(rows).to_csv(out/'all.csv',index=False)
if __name__=='__main__':main()
