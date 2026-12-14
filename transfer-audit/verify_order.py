"""Swap conditional distributions, with paired Gumbel draws across all four combinations."""
import json, torch, sys
from evaluate import model
from train import inputs, check
from summarize import read,write
from pathlib import Path

@torch.inference_mode()
def audit(n,site_seed):
    edges=json.loads(Path('additional.json').read_text()) if n==24 else [r[2] for r in json.loads(Path('forty.json').read_text())['dense']]
    assert all(len(x)==(55 if n==24 else 92) for x in edges)
    if n==24:
        main=[r[2] for r in json.loads(Path('fresh.json').read_text())['dense']]
        assert not set(map(str,main)) & set(map(str,edges))
    nets={s:model('order',s,2400) for s in [11,23]}
    rows=[]
    for lo in range(0,len(edges),8):
        e=torch.tensor(edges[lo:lo+8]).repeat_interleave(16,0)
        a=inputs(e,n)
        b=len(e);ix=torch.arange(b);k=n-1
        g=torch.Generator().manual_seed(212367+n*1000+lo)
        t=torch.rand((b,k),generator=g).sort(1).values
        def gumbel(width):
            return -torch.empty((k,b,width)).exponential_(generator=g).log()
        site_noise,color_noise=gumbel(n),gumbel(3)
        for col_seed in (11,23):
            x=torch.full((b,n),3);x[:,0]=0
            failure=torch.zeros(b,dtype=torch.long)
            for j in range(k):
                valid=x==3
                site,_=nets[site_seed](a,x,t[:,j],valid)
                _,z=nets[col_seed](a,x,t[:,j],valid)
                v=(site+site_noise[j]).argmax(1)
                y=(z[ix,v]+color_noise[j]).argmax(1)
                assert valid[ix,v].all()
                blocked=((a[ix,v,:,None]==1)&(x[:,:,None]==torch.arange(3))).any(1)
                conflict=blocked[ix,y] & (failure==0)
                failure[conflict]=1+blocked[conflict].all(1).long()
                x[ix,v]=y
            ok=(failure==0)
            assert (x<3).all() and (x[:,0]==0).all() and torch.equal(ok,check(x,e))
            for j,f in enumerate(failure.view(8,16)):
                rows.append(dict(n=n,site=site_seed,color=col_seed,graph=lo+j,trials=16,
                         wins=int((f==0).sum()),pass4=int((f==0).view(4,4).any(1).sum()),
                         conflict_with_option=int((f==1).sum()),no_legal_option=int((f==2).sum())))
    write(f'runs/swap-{site_seed}-{n}.csv',rows)
    print('verified',site_seed,n)
if __name__=='__main__':
    for n in [24,40]:audit(n,int(sys.argv[1]))
