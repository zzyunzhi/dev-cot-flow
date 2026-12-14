"""Paired intervention. Use run 23's selector for the first L writes and run 11's thereafter."""
import json,torch
from pathlib import Path
from evaluate import model
from train import inputs,check
from summarize import read,write

@torch.inference_mode()
def replay():
    nets=[model('order',s,2400) for s in [11,23]]
    edges=[r[2] for r in json.loads(Path('forty.json').read_text())['dense']]
    n=40;k=n-1
    ref={L:[r for r in read(f'old/swap-{s}-40.csv') if r['color']=='11'] for L,s in [(0,11),(k,23)]}
    results=[]
    for lo in range(0,len(edges),8):
        e=torch.tensor(edges[lo:lo+8]).repeat_interleave(16,0)
        a=inputs(e,n);b=len(e);idx=torch.arange(b)
        g=torch.Generator().manual_seed(212367+n*1000+lo)
        t=torch.rand((b,k),generator=g).sort(1).values
        def gumbel(width):return -torch.empty((k,b,width)).exponential_(generator=g).log()
        site_noise,color_noise=gumbel(n),gumbel(3)
        for L in [0,1,4,16,39]:
            x=torch.full((b,n),3);x[:,0]=0
            for j in range(k):
                blank=x==3
                p0,z=nets[0](a,x,t[:,j],blank)
                p1,_=nets[1](a,x,t[:,j],blank)
                site=p1 if j<L else p0
                i=(site+site_noise[j]).argmax(1)
                assert blank[idx,i].all()
                x[idx,i]=(z[idx,i]+color_noise[j]).argmax(1)
            assert (x[:,0]==0).all() and (x<3).all()
            for q,hits in enumerate(check(x,e).view(8,16)):
                w=int(hits.sum());v=int(hits.view(4,4).any(1).sum())
                if L in ref:
                    assert w==int(ref[L][lo+q]['wins']) and v==int(ref[L][lo+q]['pass4'])
                results.append(dict(prefix=L,graph=lo+q,wins=w,pass4=v))
        print('done',lo+8,flush=True)
    write('prefix-swap.csv',results)
    for l in (0,1,4,16,39):
        rows=[r for r in results if r['prefix']==l]
        print(l,sum(r['pass4'] for r in rows)/192)
if __name__=='__main__': replay()
