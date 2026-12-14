"""Feed every policy the same viable prefixes. The second decision uses the mean time 2/n."""
from pathlib import Path
import json, torch, numpy as np
from evaluate import model
from train import inputs
from summarize import write

def cases(n):
    if n==6:return json.loads(Path('graphs.json').read_text())['six']
    return json.loads(Path('fresh.json' if n==24 else 'forty.json' if n==40 else f'panel-{n}.json').read_text())['dense']

@torch.inference_mode()
def probe():
    rows=[]
    for n in (6,12,16,20,24,28,32,36,40):
        edges=torch.tensor([e for _,_,e in cases(n)])
        a=inputs(edges,n)
        graph,neigh=(a[:,0]==1).nonzero(as_tuple=True)
        both=(a[graph,neigh]==1)&(a[graph,0]==1)
        keep=both.any(1)&(both.sum(1)<n-2)
        graph,neigh,both=graph[keep].repeat_interleave(2),neigh[keep].repeat_interleave(2),both[keep].repeat_interleave(2,0)
        b=len(graph)
        x=torch.full((b,n),3)
        x[:,0]=0
        x[torch.arange(b),neigh]=1+torch.arange(b)%2
        any_neighbor=(a[graph,neigh]==1)|(a[graph,0]==1)
        assert b and (both.sum(1)>0).all() and (x[both]==3).all()
        for clock,actor in [('bridge','order'),('mean','det')]:
            for seed in (11,23,47):
                net=model(actor,seed,2400)
                blank=torch.full((len(a),n),3);blank[:,0]=0
                lp,_=net(a,blank,torch.full((len(a),),1/n),blank==3)
                touch0=(lp.exp()*(a[:,0]==1)).sum(1).mean().item()
                sel=[];col=[]
                for i in range(0,b,128):
                    xs=x[i:i+128]
                    scores,z=net(a[graph[i:i+128]],xs,torch.full((len(xs),),2/n),xs==3)
                    sel.append(scores.exp())
                    col.append(z.softmax(-1))
                p=torch.cat(sel);c=torch.cat(col)
                target=2-torch.arange(b)%2
                blue=c[torch.arange(b),:,target]
                forced=(p*both).sum(1)
                nonadj=(p*~any_neighbor).sum(1)
                assert (forced+nonadj<=1+1e-5).all()
                right=(blue*both).sum(1)/both.sum(1)
                rows.append(dict(n=n,clock=clock,seed=seed,prefixes=b,graphs=int(graph.unique().numel()),
                          first_adjacent=touch0,uniform=both.float().mean(0).sum().item()/(n-2),
                          forced=forced.mean().item(),neither=nonadj.mean().item(),correct_if_forced=right.mean().item()))
    write('same-prefix.csv',rows)
    for r in rows:
        if r['n'] in [6,24,40]:
            print(r['n'],r['clock'],r['seed'],r['prefixes'],[round(100*r[k],2) for k in ['first_adjacent','uniform','forced','neither','correct_if_forced']])
if __name__=='__main__':probe()
