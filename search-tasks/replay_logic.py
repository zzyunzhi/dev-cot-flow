"""Recompute all held-out learned-order and fixed-order 2-SAT scores.
Supply the extracted construction-refinement evidence archive as the argument.
"""
import sys,json,math,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
from torch.nn import functional as fn
torch.set_num_threads(1)
def rng(s):return torch.Generator().manual_seed(s)
@torch.inference_mode()
def replay(w,clauses,n,key,learn):
    m=len(clauses)
    R=torch.eye(n,dtype=torch.long)[None].repeat(m,1,1)
    for row,cs in enumerate(clauses):
        for i,j,a,b in cs:
            assert i<j and R[row,i,j]==0
            R[row,i,j]=2+2*a+b
            R[row,j,i]=2+2*b+a
    x=torch.full((m,n),2)
    x[:,0]=0
    t=torch.rand(m,n-1,generator=rng(key+300000000)).sort(1).values
    r=rng(key)
    torch.randint(0,2,(m,n),generator=r)
    u=torch.rand((n-1,m,n-1),generator=r)
    o=torch.rand((n-1,m),generator=rng(key+500000000))
    rows=torch.arange(m)
    def linear(x,k):return fn.linear(x,w[k+'.weight'],w.get(k+'.bias'))
    def layer(x,k):return fn.layer_norm(x,[32],w[k+'.weight'],w[k+'.bias'])
    pos=torch.zeros_like(x)
    pos[:,0]=1
    alt=0
    for step in range(n-1):
        h=w['color.weight'][x]+w['clue.weight'][pos]+linear(t[:,step,None,None],'clock')
        for j in range(2):
            k=f'layers.{j}.'
            z=linear(layer(h,k+'ln'),k+'qkv')
            a,b,c=[v.reshape(m,n,4,8).transpose(1,2) for v in z.chunk(3,-1)]
            p=(a@b.transpose(-2,-1))/math.sqrt(8)+w[k+'bias'][R].permute(0,3,1,2)
            h=h+linear((p.softmax(-1)@c).transpose(1,2).flatten(-2),k+'o')
            h=h+linear(fn.gelu(linear(layer(h,k+'ff.0'),k+'ff.1')),k+'ff.3')
        read=layer(h,'head.0')
        assert (x.eq(2).sum(1)==n-1-step).all()
        if learn:
            logits=linear(read,'site').squeeze(-1)
            site=fn.log_softmax(torch.where(x==2,logits,-torch.inf),dim=-1).double().exp()
            assert (site[x!=2]==0).all()
            cdf=site.cumsum(-1)
            pick=torch.searchsorted(cdf,(o[step]*cdf[:,-1])[:,None],right=True)[:,0]
        else:pick=rows*0+step+1
        assert (x[rows,pick]==2).all()
        alt+=int((pick!=step+1).sum())
        prob=linear(read,'head.1')[rows,pick].softmax(-1)
        x[rows,pick]=(u[step,rows,pick-1]>=prob[:,0]).long()
    assert (x[:,0]==0).all() and (x<2).all()
    result=''.join('1' if all(v[i]!=a or v[j]!=b for i,j,a,b in cs) else '0' for cs,v in zip(clauses,x.tolist()))
    return result,alt
def job(args):
    root,arm,s=args
    data=json.loads((root/'formulas.json').read_text())
    w=torch.load(root/f'runs/{arm}-{s}-2400.pt',weights_only=True,map_location='cpu')['actor']
    learn=arm.startswith('order')
    scores={};calls=nonindex=0
    for label,panels in data.items():
        n=int(label)
        for density,cases in panels.items():
            assert all((n,len(c)) not in [(6,8),(9,12),(12,16),(15,20)] for c in cases)
            for rep in range(4):
                for lo in range(0,len(cases),48):
                    key=(430000000 if n in [14,22,34] else 70000000)+1900000*s+30000*n+100*rep+lo+5000*(density=='sparse')
                    batch=cases[lo:lo+48]
                    labels,changes=replay(w,batch,n,key,learn)
                    calls+=len(batch)*(n-1);nonindex+=changes
                    scores[(label,density,rep,lo)]=labels
    with open(root/f'scores/{arm}-{s}/scores.csv') as stream:
        oracle={(q['n'],q['density'],int(q['rep']),int(q['start'])):q['labels'] for q in csv.DictReader(stream)}
    assert scores.keys()==oracle.keys()
    errors=sum(sum(a!=b for a,b in zip(scores[k],oracle[k],strict=True)) for k in scores)
    full=''.join(scores.values())
    dense=''.join(scores[k] for k in scores if k[:2]==('40','dense'))
    out=[arm,s,len(full),full.count('1'),calls,nonindex,len(dense),dense.count('1'),errors]
    print(*out,flush=True)
    return out
if __name__=='__main__':
    tasks=[(Path(sys.argv[1]),arm,seed) for arm in ['order-grpo','order-ac','fixed-grpo','fixed-ac'] for seed in [11,23,47]]
    with ProcessPoolExecutor(3) as pool,open('replay-logic.csv','w',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(['arm','seed','attempts','wins','calls','non_index_writes','dense40_attempts','dense40_wins','score_differences'])
        for row in pool.map(job,tasks):w.writerow(row);stream.flush()
