"""Bernoulli sampling of labeled Criteo DAC rows in source order."""
import argparse,gzip,hashlib,json,random
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--rate',type=float,default=.033);p.add_argument('--seed',type=int,default=20261127);a=p.parse_args()
    if not 0<a.rate<=1:raise ValueError('rate outside (0,1]')
    dst=Path(a.out);dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():raise FileExistsError(dst)
    rng=random.Random(a.seed);n=k=0;h=hashlib.sha256();tmp=dst.with_name(dst.name+'.partial');op=gzip.open if a.data.endswith('.gz') else open
    with op(a.data,'rb') as src,open(tmp,'wb') as out:
        for line in src:
            n+=1
            if rng.random()>=a.rate:continue
            fields=line.rstrip(b'\r\n').split(b'\t')
            if len(fields)!=40 or fields[0] not in (b'0',b'1'):raise ValueError(f'Invalid labeled DAC row {n}')
            out.write(line);h.update(line);k+=1
    if not k:raise ValueError('empty sample')
    tmp.rename(dst);report=dict(source=a.data,source_rows=n,sampled_rows=k,rate=a.rate,seed=a.seed,sha256=h.hexdigest(),ordered=True)
    dst.with_suffix('.sample.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
