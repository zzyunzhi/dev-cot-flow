"""Decompose decision risk on the original graph-coloring trajectories.
Point argv[1] at the unpacked search-behavior evidence directory.
"""
import csv,json,sys
from pathlib import Path
from probe import site_metrics
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
import torch
from score import trace,load,OFFSET
from oracle import Feasible

def audit(arm,s,n):
    net=load(arm,s)
    data=json.loads((root/('fresh.json' if n==24 else 'forty.json')).read_text())
    edges=torch.tensor([g[2] for g in data['dense']])
    with open(root/f'scores/{arm}-{s}/selector.csv') as f:
        saved={int(x['graph']):x for x in csv.DictReader(f) if int(x['n'])==n}
    key=OFFSET['original']+1900000*s+30000*n
    for lo in range(0,len(edges),48):
        e=edges[lo:lo+48]
        win,boards,sites,d,lp=trace(net,'order',e,n,key+lo,True)
        for i,row in enumerate(e.tolist()):
            if lo+i not in saved:continue
            old=saved[lo+i]
            j=int(old['call'])
            x=boards[i,j].tolist()
            judge=Feasible(n,row)
            assert judge(x)
            blanks=[k for k,v in enumerate(x) if v==3]
            forced=[k for k in blanks if len({c for u,c in enumerate(x) if c<3 and (judge.adj[k]>>u)&1})==2]
            risk={}
            for k in blanks:
                y=x.copy()
                r=0.
                for c in range(3):
                    y[k]=c
                    if not judge(y):r+=float(lp[j][i,k,c])
                risk[k]=r
            metrics=site_metrics(blanks,forced,d[j][i].tolist(),risk)
            sizes={k:3-len({c for u,c in enumerate(x) if c<3 and (judge.adj[k]>>u)&1}) for k in blanks}
            assert set(sizes.values())<={1,2,3}
            by_count=0.
            for count in set(sizes.values()):
                ids=[k for k in blanks if sizes[k]==count]
                mass=sum(float(d[j][i,k]) for k in ids)
                by_count+=mass*sum(risk[k] for k in ids)/len(ids)
            metrics['matching_legal_count']=by_count
            for field,check in [('uniform','risk_uniform'),('learned','risk_selected'),('picked_forced','picked_forced')]:
                assert abs(metrics[field]-float(old[check]))<1e-6
            yield dict(arm=arm,seed=s,n=n,graph=lo+i,step=j,**metrics)
if __name__=='__main__':
    # The original evaluator resolves run paths from the working directory.
    import os
    out=Path('color-choices-exact.csv').resolve()
    os.chdir(root)
    with open(out,'x',newline='') as f:
        w=None
        for a in ('order-grpo','order-ac'):
            for s in (11,23,47):
                for n in (24,40):
                    for r in audit(a,s,n):
                        if w is None:
                            w=csv.DictWriter(f,fieldnames=r.keys())
                            w.writeheader()
                        w.writerow(r)
                print(a,s,'verified',flush=True)
