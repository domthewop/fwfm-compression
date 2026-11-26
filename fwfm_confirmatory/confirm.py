"""FwFM compression benchmark."""
import argparse,copy,hashlib,json,os,platform,time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.sparse import csr_matrix
import torch
from benchmark_v4 import FM,train,fit,coeff,batches,metrics


def sync(dev):
    if dev.type=='cuda':torch.cuda.synchronize(dev)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for s in iter(lambda:f.read(2**20),b''):h.update(s)
    return h.hexdigest()

def load(a):
    if a.synthetic:
        rng=np.random.default_rng(81);x=rng.integers(0,20,(a.rows,8));x[:,1]=np.where(rng.random(a.rows)<.6,x[:,0],x[:,1]);df=pd.DataFrame(x.astype(str));y=rng.binomial(1,1/(1+np.exp(-(-1.2+2*(x[:,0]==x[:,1])+1.0*(x[:,2]%2==0))))).astype('float32')
    elif a.format=='criteo':
        df=pd.read_csv(a.data,sep='\t',header=None,dtype=str,nrows=a.rows);assert df.shape[1]==40,'Expected labeled headerless DAC TSV (40 columns)';y=pd.to_numeric(df.pop(0)).to_numpy('float32');df.columns=[f'I{i}' for i in range(1,14)]+[f'C{i}' for i in range(1,27)]
        # Fixed discretization of numeric features.
        for c in df.columns[:13]:
            v=pd.to_numeric(df[c],errors='raise');nonmissing=v.notna();high=nonmissing&(v>2);df.loc[high,c]=('log_'+np.floor(np.log(v[high])**2).astype(int).astype(str));df.loc[nonmissing&~high,c]=('small_'+v[nonmissing&~high].astype(int).astype(str))
    else:
        df=pd.read_csv(a.data,dtype=str,nrows=a.rows);y=pd.to_numeric(df.pop('click')).to_numpy('float32');df=df.drop(columns=['id'],errors='ignore')
        if 'hour' in df and not df['hour'].str.fullmatch(r'\d{2}').all():raise ValueError('Use sample_avazu.py to recode raw timestamps first')
    assert np.isin(y,[0,1]).all();n=len(y);s=tuple(map(int,[.65*n,.75*n,.85*n]));a.field_names=list(map(str,df.columns));counts=[];X=np.empty(df.shape,dtype=np.int32);off=0
    for j,c in enumerate(df):
        v=df[c].fillna('__MISSING__').astype(str);vc=v.iloc[:s[0]].value_counts();keys=vc[vc>=a.min_count].head(a.max_vocab).index;lookup=pd.Series(np.arange(1,len(keys)+1),index=keys);X[:,j]=v.map(lookup).fillna(0).to_numpy(np.int32)+off;counts.append(len(keys)+1);off+=counts[-1]
    a.counts=counts;a.nvoc=off
    return torch.from_numpy(X).long(),torch.from_numpy(y),s

@torch.no_grad()
def predict(model,x,a,dev):
    return np.concatenate([model(x[sl].to(dev)).float().cpu().numpy() for sl in batches(0,len(x),a.batch)]).astype(np.float64)

@torch.no_grad()
def features(model,x,a,dev,i,j):
    return np.concatenate([model.e(x[sl].to(dev)).double().cpu().numpy() for sl in batches(0,len(x),a.batch)])

def groups(x):
    # Per-field empirical categorical projections, including OOV if observed.
    ans=[];n,m=x.shape
    for j in range(m):
        ids,inv=np.unique(x[:,j],return_inverse=True);counts=np.bincount(inv);H=csr_matrix((np.ones(n),(inv,np.arange(n))),shape=(len(ids),n));ans.append((ids,inv,counts,H))
    return ans

def project(z,g,sweeps,tol=1e-7,force=False):
    # Cyclic orthogonal projections: residual tends to orthogonal complement
    # of sum of field main-effect spaces. Finite iterations are approximate.
    residual=z.copy();original=max(np.linalg.norm(z),1e-30);hist=[];corrections=[np.zeros((len(ids),z.shape[1])) for ids,_,_,_ in g] if z.shape[1]==1 else None
    for sweep in range(sweeps):
        step=0.
        for k,(_,inv,count,H) in enumerate(g):
            avg=(H@residual)/count[:,None];d=avg[inv];residual-=d;step+=float(np.linalg.norm(d)**2)
            if corrections is not None:corrections[k]+=avg
        hist.append(float(np.sqrt(step)/original))
        if not force and hist[-1]<tol:break
    # Max relative norm of remaining projection, on all fields.
    violation=max(float(np.linalg.norm(((H@residual)/count[:,None])[inv])/original) for _,inv,count,H in g)
    return residual,corrections,hist,violation

@torch.no_grad()
def student_from(teacher,a,dev,f,s,means=None,err=None,extra=None):
    m=len(a.counts);student=FM(a.nvoc,m,a.dim,f.shape[1]).to(dev);student.e.weight.copy_(teacher.e.weight);student.l.weight.copy_(teacher.l.weight);student.b.copy_(teacher.b);student.a.copy_(torch.as_tensor(f,device=dev,dtype=student.a.dtype));student.s.copy_(torch.as_tensor(s,device=dev,dtype=student.s.dtype));i,j=np.triu_indices(m,1)
    if means is not None:
        E=np.zeros((m,m));E[i,j]=E[j,i]=err;h=E@means;const=float(err@np.einsum('pd,pd->p',means[i],means[j]));student.b.sub_(const);off=0
        for k,n in enumerate(a.counts):
            sl=slice(off,off+n);student.l.weight[sl,0].add_(student.e.weight[sl]@torch.as_tensor(h[k],device=dev,dtype=student.e.weight.dtype));off+=n
    if extra is not None:
        for ids,delta in extra:student.l.weight[torch.as_tensor(ids,device=dev),0]+=torch.as_tensor(delta[:,0],device=dev,dtype=student.l.weight.dtype)
    return student.eval()

@torch.no_grad()
def audit(model,x,a,dev):
    # Compare up to 4096 observations against a dense FP64 reference.
    x=x[:4096].to(dev);v=model.e(x).double();f=model.a.double();s=model.s.double();r=(f*s)@f.T;r-=torch.diag_embed(r.diagonal());ref=model.l(x).double().sum((1,2))+model.b.double()+.5*torch.einsum('bmd,mn,bnd->b',v,r,v);return float((model(x).double()-ref).abs().max())

def evaluate(model,x,y,t,a,dev):
    pred=predict(model,x,a,dev);err=audit(model,x,a,dev) if model.rank else 0.;ok=bool(np.isfinite(pred).all() and err<=2e-4)
    if not ok:return dict(audit_pass=False,serving_error=err)
    kl=np.mean(np.logaddexp(0,pred)-np.logaddexp(0,t)-(1/(1+np.exp(-np.clip(t,-500,500))))*(pred-t));return dict(audit_pass=True,serving_error=err,mse=float(np.mean((t-pred)**2)),kl=float(kl),**metrics(y,pred))

def refine(model,x,targets,val,tval,a,dev,seed,tag,trace,cap):
    model.e.weight.requires_grad_(False);model.s.requires_grad_(False);model.a.requires_grad_(not tag['method'].startswith('linear_only'));model.train();params=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.Adam(params,lr=a.distill_lr);rng=torch.Generator().manual_seed(seed);tx=torch.as_tensor(targets,dtype=torch.float32,device=dev);best=float('inf');state=None;bestep=0;sync(dev);start=time.perf_counter();train_time=0.
    for ep in range(a.distill_epochs+1):
        if ep:
            sync(dev);st=time.perf_counter()
            for idx in torch.randperm(len(x),generator=rng).split(a.batch):
                opt.zero_grad();pred=model(x[idx].to(dev));target=tx[idx.to(dev)];loss=torch.nn.functional.binary_cross_entropy_with_logits(pred,target.sigmoid()) if tag['method'].startswith('kl_') else (pred-target).square().mean();loss.backward();opt.step()
                with torch.no_grad():model.a.clamp_(-cap,cap)
            sync(dev);train_time+=time.perf_counter()-st
        model.eval();p=predict(model,val,a,dev);mse=float(np.mean((p-tval)**2));cal=float(np.mean((predict(model,x,a,dev)-targets)**2));valkl=float(np.mean(np.logaddexp(0,p)-np.logaddexp(0,tval)-(1/(1+np.exp(-np.clip(tval,-500,500))))*(p-tval)));score=valkl if tag['method'].startswith('kl_') else mse;trace.append(dict(**tag,epoch=ep,val_mse=mse,val_kl=valkl,cal_mse=cal,train_seconds=train_time,elapsed_seconds=time.perf_counter()-start))
        if np.isfinite(score) and score<best:best=score;bestep=ep;state=[p.detach().clone() for p in params]
        model.train()
    if state is None:raise RuntimeError('No finite refinement checkpoint')
    with torch.no_grad():
        for p,v in zip(params,state):p.copy_(v)
    model.eval();sync(dev);return bestep,time.perf_counter()-start,best

class Pruned(torch.nn.Module):
    def __init__(self,teacher,k):
        super().__init__();self.e=copy.deepcopy(teacher.e);self.l=copy.deepcopy(teacher.l);self.b=torch.nn.Parameter(teacher.b.detach().clone());r=teacher.matrix().detach();i,j=torch.triu_indices(len(r),len(r),1,device=r.device);ix=torch.topk(r[i,j].abs(),min(k,len(i))).indices;self.register_buffer('i',i[ix]);self.register_buffer('j',j[ix]);self.register_buffer('w',r[i[ix],j[ix]])
    def forward(self,x):
        v=self.e(x);return self.l(x).sum((1,2))+self.b+((v[:,self.i]*v[:,self.j]).sum(-1)*self.w).sum(-1)

class FrozenServe(torch.nn.Module):
    """Freeze serving-time constants in both full and DPLR models."""
    def __init__(self,model):
        super().__init__();self.e=copy.deepcopy(model.e);self.l=copy.deepcopy(model.l);self.register_buffer('b',model.b.detach().clone());self.rank=model.rank
        if self.rank:
            self.register_buffer('a',model.a.detach().clone());self.register_buffer('s',model.s.detach().clone());self.register_buffer('dia',(model.a.square()*model.s).sum(1).detach().clone())
        else:self.register_buffer('r',model.matrix().detach().clone())
    def forward(self,x):
        v=self.e(x);base=self.l(x).sum((1,2))+self.b
        if self.rank:
            q=v.transpose(1,2)@self.a
            return base+.5*((q.square().sum(1)*self.s).sum(1)-(v.square().sum(-1)*self.dia).sum(1))
        return base+.5*((v.transpose(1,2)@self.r)*v.transpose(1,2)).sum((1,2))

@torch.no_grad()
def latency(model,x,a,dev,tag,records):
    # Resident inputs, eager kernels, batch wall-clock (sync per call), no transfer.
    for device in [torch.device('cpu')]+([dev] if dev.type=='cuda' else []):
        original=copy.deepcopy(model).to(device).eval();m=FrozenServe(original).to(device).eval() if isinstance(original,FM) else original;fixed=x[:min(len(x),4096)].to(device);ref=m(fixed).float();kernel_err=float((ref-original(fixed).float()).abs().max());
        if kernel_err>2e-4:raise RuntimeError(f'Frozen serving kernel discrepancy {kernel_err}')
        del original
        for dtype in ([torch.float32,torch.float16,torch.bfloat16] if device.type=='cuda' else [torch.float32]):
            m2=copy.deepcopy(m).to(dtype=dtype);p=m2(fixed).float();err=(p-ref).abs();precision=dict(precision_max_abs=float(err.max()),precision_mse=float(err.square().mean()),precision_finite=bool(torch.isfinite(p).all()),fp32_kernel_max_abs=kernel_err)
            for bs in a.latency_batches:
                xx=fixed[:min(bs,len(fixed))];reps=a.latency_reps
                for _ in range(8):m2(xx)
                sync(device);times=[]
                for _ in range(reps):
                    t=time.perf_counter_ns();m2(xx);sync(device);times.append((time.perf_counter_ns()-t)/1000)
                records.append(dict(**tag,device=str(device),dtype=str(dtype),batch=len(xx),median_us=float(np.median(times)),p95_us=float(np.quantile(times,.95)),reps=reps,**precision))
            del m2
        del m


def run(a,X,Y,split,dev,out,seed):
    n,m=X.shape;tr,va,ca=split;test=X[ca:];yt=Y[ca:].numpy();i,j=np.triu_indices(m,1);p=len(i);rng=np.random.default_rng(20261127+seed);pool=rng.permutation(np.arange(va,ca));nval=max(1,int(.1*len(pool)));val=X[pool[:nval]];idx=pool[nval:];sizes=sorted(set(min(k,len(idx)) for k in a.cal_sizes));maxn=max(sizes);xcal=X[idx[:maxn]];rows=[];trace=[];lat=[];pro=[]
    path=out/f'teacher_{seed}.pt';start=time.perf_counter()
    if path.exists():
        ck=torch.load(path,map_location='cpu',weights_only=True);teacher=FM(a.nvoc,m,a.dim).to(dev);teacher.load_state_dict(ck['state']);teacher.eval();ep=ck['epoch'];secs=ck['seconds']
    else:
        teacher,ep,secs=train(X,Y,split,a,0,seed,dev);torch.save(dict(state={k:v.cpu() for k,v in teacher.state_dict().items()},epoch=ep,seconds=secs),path)
    print('teacher',seed,ep,flush=True);t=predict(teacher,test,a,dev);tval=predict(teacher,val,a,dev);tc=predict(teacher,xcal,a,dev);rows.append(dict(seed=seed,rank=m,method='teacher',cal_n=0,epochs=ep,train_seconds=secs,mse=0.,**metrics(yt,t)));w=teacher.matrix().detach().cpu().double().numpy()[i,j];cap=a.factor_cap*max(1.,float(np.sqrt(np.max(np.abs(w)))));sync(dev);fst=time.perf_counter();V=features(teacher,xcal,a,dev,i,j);sync(dev);feature_seconds=time.perf_counter()-fst;Vtest=features(teacher,test[:4096],a,dev,i,j); ztest=np.column_stack([np.einsum('bd,bd->b',Vtest[:,ii],Vtest[:,jj]) for ii,jj in zip(i,j)])
    offset=0;fields=[]
    for jj,count in enumerate(a.counts):
        fields.append(dict(seed=seed,field=a.field_names[jj],vocab=count,cal_oov=float((xcal[:,jj]==offset).float().mean()),test_oov=float((test[:,jj]==offset).float().mean()),cal_variance=float(V[:,jj].var(axis=0).sum())))
        offset+=count
    pd.DataFrame(fields).to_csv(out/f'fields_{seed}.csv',index=False)
    if a.latency:latency(teacher,test,a,dev,dict(seed=seed,rank=m,method='teacher'),lat)
    # Rank-zero controls at the largest calibration size.
    for centered in [False,True]:
        zero=student_from(teacher,a,dev,np.zeros((m,1)),np.ones(1),V.mean(0) if centered else None,w)
        rows.append(dict(seed=seed,rank=0,method='centered_zero' if centered else 'raw_zero',cal_n=maxn if centered else 0,**evaluate(zero,test,yt,t,a,dev)))
        del zero
    # Supervised and pruned controls once per teacher, outside calibration sweep.
    for rank in a.ranks:
        if a.train_dplr:
            s,epoch,seconds=train(X,Y,split,a,rank,seed,dev);rows.append(dict(seed=seed,rank=rank,method='supervised',cal_n=0,epochs=epoch,train_seconds=seconds,**evaluate(s,test,yt,t,a,dev)))
            if a.latency:latency(s,test,a,dev,dict(seed=seed,rank=rank,method='supervised'),lat)
            del s
        pm=Pruned(teacher,m*rank+rank).eval();pred=predict(pm,test,a,dev);rows.append(dict(seed=seed,rank=rank,method='magnitude_pruned',cal_n=0,mse=float(np.mean((t-pred)**2)),**metrics(yt,pred)))
        if a.latency:latency(pm,test,a,dev,dict(seed=seed,rank=rank,method='magnitude_pruned'),lat)
        del pm
    for k in sizes:
        print('seed',seed,'calibration',k,flush=True);sync(dev);st=time.perf_counter();v=V[:k];mu=v.mean(0);u=v-mu;z=np.empty((k,p));zc=np.empty_like(z)
        # Avoid materializing N x pairs x embedding_dim.
        for l,(ii,jj) in enumerate(zip(i,j)):
            z[:,l]=np.einsum('bd,bd->b',v[:,ii],v[:,jj]);zc[:,l]=np.einsum('bd,bd->b',u[:,ii],u[:,jj])
        C=np.einsum('bmd,bme->mde',u,u)/k;RC=np.einsum('bmd,bme->mde',v,v)/k;G=z.T@z/k;Gc=zc.T@zc/k;shared=time.perf_counter()-st;ut=Vtest-mu;zctest=np.column_stack([np.einsum('bd,bd->b',ut[:,ii],ut[:,jj]) for ii,jj in zip(i,j)]);rawrms=np.sqrt(np.maximum(np.trace(RC,axis1=1,axis2=2),0));crms=np.sqrt(np.maximum(np.trace(C,axis1=1,axis2=2),0));floor=max(1e-8,a.scale_floor_rel*float(np.median(rawrms[rawrms>0]) if np.any(rawrms>0) else 1.));proj=None
        if k in a.projection_sizes:
            st=time.perf_counter();g=groups(xcal[:k].numpy());zr,_,hist,violation=project(zc,g,a.projection_sweeps);Gp=zr.T@zr/k;pt=time.perf_counter()-st;proj=(g,zr,Gp,len(hist),pt);pro.append(dict(seed=seed,cal_n=k,sweeps=len(hist),last_relative_step=hist[-1],max_relative_group_residual=violation,seconds=pt))
        for rank in a.ranks:
            methods=['raw_rms','raw_full','centered_rms','centered_cov','centered_full']
            if k==maxn and a.nuclear:methods+=['nuclear']
            if proj is not None:methods+=['variable_projection']
            for name in methods:
                centered=name.startswith('centered') or name=='variable_projection';rms=np.maximum(crms if centered else rawrms,floor);scale=rms[i]*rms[j];native=name=='nuclear';objective={'raw_rms':np.ones(p),'centered_rms':np.ones(p),'centered_cov':np.einsum('pab,pab->p',C[i],C[j])/scale**2,'raw_full':G/np.outer(scale,scale),'centered_full':Gc/np.outer(scale,scale),'nuclear':'nuclear'}
                if proj is not None:objective['variable_projection']=proj[2]/np.outer(scale,scale)
                st=time.perf_counter();loss,f,sg,converged,nit=fit(w if native else w*scale,m,i,j,rank,objective[name],seed,a.steps,np.full(m,cap) if native else cap*rms);solver=time.perf_counter()-st;f=f if native else f/rms[:,None];err=w-coeff(f,sg,i,j);extra=None;projsec=0.;proj_audit=None;st=time.perf_counter()
                if name=='variable_projection':
                    g,zr,Gp,sweeps,projsec=proj;res,cor,_,_=project((zc@err)[:,None],g,sweeps,force=True);extra=[(g[jj][0],c) for jj,c in enumerate(cor)];proj_audit=float(np.max(np.abs(res[:,0]-zr@err)))
                s=student_from(teacher,a,dev,f,sg,mu if centered else None,err,extra);sync(dev);fold=time.perf_counter()-st;tag=dict(seed=seed,rank=rank,cal_n=k,method=name);row=dict(**tag,solve_seconds=solver,moment_seconds=shared,fold_seconds=fold,projection_seconds=projsec,projection_algebra_error=proj_audit,shared_feature_extract_seconds=feature_seconds,feature_extract_rows=maxn,converged=bool(converged),iterations=int(nit),cap_active=bool(np.max(abs(f))>=.999*cap),floor_fields=int(np.sum(crms<floor)))
                row.update(evaluate(s,test,yt,t,a,dev))
                expected=t[:len(Vtest)]-(zctest if centered else ztest)@err
                if extra is not None:
                    testids=test[:len(Vtest)].numpy()
                    for jj,(ids,cor) in enumerate(extra):
                        ix=np.searchsorted(ids,testids[:,jj]);valid=(ix<len(ids));safe=np.minimum(ix,len(ids)-1);valid&=ids[safe]==testids[:,jj];expected[valid]+=cor[safe[valid],0]
                fold_err=float(np.max(np.abs(predict(s,test[:len(Vtest)],a,dev)-expected)));row['fold_identity_max_abs']=fold_err;row['audit_pass']=bool(row['audit_pass'] and fold_err<=2e-4 and (proj_audit is None or proj_audit<=1e-8))
                if not row['audit_pass']:
                    print('AUDIT FAIL',tag,fold_err,flush=True)
                    for metric in ['mse','auc','logloss','kl']:row.pop(metric,None)
                rows.append(row)
                if a.latency and k==maxn and name in ['raw_full','centered_full']:latency(s,test,a,dev,tag,lat)
                if row['audit_pass'] and name in ['raw_full','centered_full'] and k in a.distill_sizes:
                    if name=='raw_full':
                        lin=copy.deepcopy(s);ltag=dict(seed=seed,rank=rank,cal_n=k,method='linear_only_raw_full');lep,ltime,lbest=refine(lin,xcal[:k],tc[:k],val,tval,a,dev,seed+rank,ltag,trace,cap);rows.append(dict(**ltag,best_epoch=lep,val_mse=lbest,refine_seconds=ltime,solve_seconds=solver,moment_seconds=shared,fold_seconds=fold,**evaluate(lin,test,yt,t,a,dev)));del lin
                    if k==maxn and a.kl_distill:
                        klmodel=copy.deepcopy(s);ktag=dict(seed=seed,rank=rank,cal_n=k,method='kl_'+name);kep,ktime,kbest=refine(klmodel,xcal[:k],tc[:k],val,tval,a,dev,seed+rank,ktag,trace,cap);rows.append(dict(**ktag,best_epoch=kep,val_kl=kbest,refine_seconds=ktime,solve_seconds=solver,moment_seconds=shared,fold_seconds=fold,**evaluate(klmodel,test,yt,t,a,dev)));del klmodel
                    rtag=dict(seed=seed,rank=rank,cal_n=k,method='joint_'+name);bestep,elapsed,best=refine(s,xcal[:k],tc[:k],val,tval,a,dev,seed+rank,rtag,trace,cap);rows.append(dict(**rtag,best_epoch=bestep,val_mse=best,refine_seconds=elapsed,solve_seconds=solver,moment_seconds=shared,fold_seconds=fold,**evaluate(s,test,yt,t,a,dev)))
                    if a.latency and k==maxn:latency(s,test,a,dev,rtag,lat)
                del s
        pd.DataFrame(rows).to_csv(out/f'results_{seed}.csv',index=False);pd.DataFrame(trace).to_csv(out/f'trace_{seed}.csv',index=False);pd.DataFrame(lat).to_csv(out/f'latency_{seed}.csv',index=False);pd.DataFrame(pro).to_csv(out/f'projection_{seed}.csv',index=False)
    print('finished seed',seed,'rows',len(rows),'elapsed',time.perf_counter()-start,flush=True)
    return rows,trace,lat,pro


def main():
    p=argparse.ArgumentParser();p.add_argument('--data');p.add_argument('--format',choices=['avazu','criteo'],default='avazu');p.add_argument('--synthetic',action='store_true');p.add_argument('--rows',type=int,default=2000000);p.add_argument('--dim',type=int,default=8);p.add_argument('--min-count',type=int,default=5);p.add_argument('--max-vocab',type=int,default=200000);p.add_argument('--batch',type=int,default=2048);p.add_argument('--epochs',type=int,default=20);p.add_argument('--patience',type=int,default=4);p.add_argument('--lr',type=float,default=.003);p.add_argument('--wd',type=float,default=.001);p.add_argument('--steps',type=int,default=1500);p.add_argument('--ranks',type=int,nargs='+',default=[1,2,4]);p.add_argument('--seeds',type=int,nargs='+',default=[41,42,43,44,45]);p.add_argument('--device',default='cuda');p.add_argument('--out',required=True);p.add_argument('--cal-sizes',type=int,nargs='+',default=[100,500,1000,5000,10000,50000,80000]);p.add_argument('--projection-sizes',type=int,nargs='+',default=[1000,10000]);p.add_argument('--projection-sweeps',type=int,default=30);p.add_argument('--distill-sizes',type=int,nargs='+',default=[1000,10000,80000]);p.add_argument('--distill-epochs',type=int,default=50);p.add_argument('--distill-lr',type=float,default=.003);p.add_argument('--scale-floor-rel',type=float,default=.05);p.add_argument('--factor-cap',type=float,default=8.);p.add_argument('--train-dplr',action='store_true');p.add_argument('--nuclear',action='store_true');p.add_argument('--latency',action='store_true');p.add_argument('--kl-distill',action='store_true');p.add_argument('--latency-batches',type=int,nargs='+',default=[1,32,1024]);p.add_argument('--latency-reps',type=int,default=100);p.add_argument('--threads',type=int,default=4);a=p.parse_args();torch.set_num_threads(a.threads);dev=torch.device(a.device);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);X,Y,split=load(a);assert min(a.cal_sizes)>0 and min(a.ranks)>0 and max(a.ranks)<X.shape[1];assert split[2]-split[1]>=10
    manifest=dict(vars(a),rows_actual=len(Y),split=split,input_sha256=None if a.synthetic else sha(a.data),source_sha256=sha(__file__),base_sha256=sha(Path(__file__).with_name('benchmark_v4.py')),torch=str(torch.__version__),scipy=scipy.__version__,numpy=np.__version__,device=str(dev),gpu=torch.cuda.get_device_name(dev) if dev.type=='cuda' else None,platform=platform.platform())
    config=out/'config.json'
    if config.exists() and json.loads(config.read_text())!=json.loads(json.dumps(manifest)):raise RuntimeError('Output config differs; use a fresh directory')
    config.write_text(json.dumps(manifest,indent=2));allr=[[],[],[],[]]
    for seed in a.seeds:
        for target,src in zip(allr,run(a,X,Y,split,dev,out,seed)):target.extend(src)
    for data,name in zip(allr,['results','trace','latency','projection']):pd.DataFrame(data).to_csv(out/f'{name}.csv',index=False)
if __name__=='__main__':main()
