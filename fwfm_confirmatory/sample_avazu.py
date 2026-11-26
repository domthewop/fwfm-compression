"""Bernoulli sampling of the Avazu training log in chronological order.
Encode timestamps as hour of day.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--rate',type=float,default=.025);p.add_argument('--seed',type=int,default=20261126);args=p.parse_args()
    if not 0<args.rate<=1:raise ValueError('rate must be in (0,1]')
    path=Path(args.out)
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(args.seed); total=0; kept=0; days={}; prev=None; headers=True
    for chunk in pd.read_csv(args.data,dtype=str,chunksize=250000):
        hour=chunk['hour']
        if not hour.str.fullmatch(r'\d{8}').all():raise ValueError('Invalid Avazu YYMMDDHH timestamps')
        if not hour.is_monotonic_increasing or (prev is not None and hour.iloc[0]<prev):raise ValueError('Data not in chronological order')
        prev=hour.iloc[-1];total+=len(chunk)
        sample=chunk.loc[rng.random(len(chunk))<args.rate].copy()
        for k,v in sample['hour'].str[:6].value_counts().items():days[k]=days.get(k,0)+int(v)
        sample['hour']=sample['hour'].str[-2:]
        sample.to_csv(path,mode='w' if headers else 'a',header=headers,index=False,compression=None)
        headers=False;kept+=len(sample)
    if not kept:raise ValueError('No rows sampled')
    report=dict(source=args.data,output=str(path),source_rows=total,sampled_rows=kept,rate=args.rate,seed=args.seed,days=dict(sorted(days.items())),hour_encoding='hour of day, 00-23',split_day_counts={})
    # Count observations by date within each split.
    offsets=np.cumsum([0]+list(report['days'].values()))
    edges=[0,int(.65*kept),int(.75*kept),int(.85*kept),kept]
    for name,lo,hi in zip(['train','early_stop','calibration','test'],edges,edges[1:]):
        report['split_day_counts'][name]={day:int(max(0,min(hi,offsets[i+1])-max(lo,offsets[i]))) for i,day in enumerate(report['days']) if min(hi,offsets[i+1])>max(lo,offsets[i])}
    path.with_suffix('.sample.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
