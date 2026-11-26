"""Train upstream FwFM model classes using the benchmark preprocessing and optimizer."""
import argparse,time,json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fwfm_confirmatory"))
import numpy as np,pandas as pd,torch
from confirm import load,sha,sync
from benchmark_v4 import batches,metrics

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--format',choices=['avazu','criteo'],required=True);p.add_argument('--out',required=True);p.add_argument('--rows',type=int,default=2000000);p.add_argument('--dim',type=int,default=8);p.add_argument('--batch',type=int,default=2048);p.add_argument('--epochs',type=int,default=20);p.add_argument('--patience',type=int,default=4);p.add_argument('--lr',type=float,default=.003);p.add_argument('--wd',type=float,default=.001);p.add_argument('--min-count',type=int,default=5);p.add_argument('--max-vocab',type=int,default=200000);p.add_argument('--seeds',type=int,nargs='+',default=[41,42,43]);p.add_argument('--ranks',type=int,nargs='+',default=[0,1,2]);p.add_argument('--device',default='cuda');a=p.parse_args();a.synthetic=False;torch.set_num_threads(4)
    # AdamW requires dense gradients.
    from src.torchfm.torch_utils import constants
    constants.sparseGrads=False
    from src.torchfm.model.fwfm import FieldWeightedFactorizationMachineModel
    from src.torchfm.model.low_rank_fwfm import LowRankFieldWeightedFactorizationMachineModel
    X,Y,split=load(a);tr,va,ca=split;dev=torch.device(a.device);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);records=[];trace=[]
    (out/'config.json').write_text(json.dumps(dict(vars(a),input_sha256=sha(a.data),split=split,torch=str(torch.__version__),upstream='eee4f2242d7440bdf4dd162d4d7d3e91a064ffea',sparse_gradients=False),indent=2))
    def predict(m,x):
        with torch.no_grad():return np.concatenate([m((x[sl].to(dev),))[0].reshape(-1).cpu().numpy() for sl in batches(0,len(x),a.batch)])
    for seed in a.seeds:
        for rank in a.ranks:
            torch.manual_seed(seed);m=(LowRankFieldWeightedFactorizationMachineModel(a.nvoc-1,a.dim,X.shape[1],rank) if rank else FieldWeightedFactorizationMachineModel(a.nvoc-1,a.dim,X.shape[1])).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=a.wd);best=float('inf');state=None;epbest=0;sync(dev);start=time.perf_counter()
            for ep in range(1,a.epochs+1):
                m.train()
                for ids in torch.randperm(tr).split(a.batch):
                    opt.zero_grad();pred=m((X[ids].to(dev),))[0].reshape(-1);loss=torch.nn.functional.binary_cross_entropy_with_logits(pred,Y[ids].to(dev));loss.backward();opt.step()
                m.eval();v=metrics(Y[tr:va].numpy(),predict(m,X[tr:va]));trace.append(dict(seed=seed,rank=rank,epoch=ep,**v))
                if v['logloss']<best:best=v['logloss'];epbest=ep;state={k:t.detach().cpu().clone() for k,t in m.state_dict().items()}
                elif ep-epbest>=a.patience:break
            m.load_state_dict(state);m.eval();sync(dev);row=dict(seed=seed,rank=rank,epoch=epbest,train_seconds=time.perf_counter()-start,**metrics(Y[ca:].numpy(),predict(m,X[ca:])));records.append(row);print(row,flush=True);pd.DataFrame(records).to_csv(out/'results.csv',index=False);pd.DataFrame(trace).to_csv(out/'trace.csv',index=False)
if __name__=='__main__':main()
