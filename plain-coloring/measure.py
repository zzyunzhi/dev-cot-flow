"""Paired graph evaluation. Never select a winner using the test folders."""
from pathlib import Path
import math,sys,csv,json,os,time
import torch
import train,mixed
from mixed import create,draw,schedule,check,inputs
from panels import panels
ROOT=Path(__file__).resolve().parent
ARCH=('base',)
MODES=('fixed','order','flow')
SEEDS=(11,23,47)
VAL=(14,22,34)
TEST=(12,16,20,24,28,32,36,40)
BUDGETS=(5,10,20,40,80,160,320)
def prefix(m,a,s):
    return ROOT/'runs'/a/f'{m}-{s}'
def load(m,a,s,step=2400):
    assert a=='base'
    model=create(m,s)
    state=torch.load(f'{prefix(m,a,s)}-{step}.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(state)
    assert all(v.isfinite().all() for v in model.parameters())
    return model.eval()
@torch.inference_mode()
def trial(net,mode,e,n,k,key,rule='random'):
    b=len(e)
    a=inputs(e,n)
    t=schedule(rule,b,k,key)
    assert (t[:,1:]>=t[:,:-1]).all() and t.shape==(b,k)
    gen=torch.Generator().manual_seed(key)
    x=torch.randint(3,(b,n),generator=gen);x[:,0]=0
    if mode!='flow':
        assert k==n-1
        x[:,1:]=3
    u=torch.rand(k,b,n-1,generator=gen)
    if mode=='order':
        r=torch.rand(k,b,generator=torch.Generator().manual_seed(key+500000000))
    ix=torch.arange(b)
    for j in range(k):
        if mode=='order':
            site,z=net(a,x,t[:,j],x==3)
            cdf=site.double().exp().cumsum(1)
            ids=(cdf<=r[j,:,None]*cdf[:,-1:]).sum(1)
            assert (x[ix,ids]==3).all()
            lp=z[ix,ids].log_softmax(-1)
            x[ix,ids]=draw(lp,u[j,ix,ids-1])
        elif mode=='fixed':
            lp=net(a,x,t[:,j],vertex=j+1)[:,0].log_softmax(-1)
            x[:,j+1]=draw(lp,u[j,:,j])
        else:
            assert mode=='flow'
            lp=net(a,x,t[:,j])
            x[:,1:]=draw(lp,u[j])
        assert torch.isfinite(lp).all() and (lp.exp().sum(-1)-1.).abs().max()<.0001
    assert (x[:,0]==0).all() and (x<3).all()
    wins=check(x,e)
    assert torch.equal(wins,~(((x[:,:,None]==x[:,None,:])&(a==1)).any(1).any(1)))
    return wins

def evaluate(mode,variant,seed,split):
    assert split in ('val','test','new','heat')
    out=ROOT/'scores'/split/f'{mode}-{variant}-{seed}.csv'
    out.parent.mkdir(exist_ok=True,parents=True)
    if out.exists():return
    net=load(mode,variant,seed)
    sizes={'val':VAL,'test':TEST,'new':(24,40),'heat':TEST}[split]
    offset={'val':430000000,'test':70000000,'new':590000000,'heat':70000000}[split]
    with out.with_suffix('.partial').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('split mode variant seed n density edges budget calls graphs repeats valid trials pass4 graph_counts'.split())
        for n in sizes:
            choices=panels(n,'test' if split=='heat' else split)
            for name,graphs in choices.items():
                e=torch.tensor([r[2] for r in graphs])
                assert all(r[0]==i and r[1]==n for i,r in enumerate(graphs))
                tests=[] if split=='heat' else [('standard',n-1,4)]
                if mode=='flow' and name=='dense' and split in ('val','heat'):
                    tests.extend(('sweep',k,1) for k in BUDGETS)
                for budget,k,reps in tests:
                    wins=torch.zeros(len(e),dtype=torch.long)
                    for rep in range(reps):
                        key=offset+1900000*seed+30000*n+rep*100+5000*int(name=='sparse')
                        for lo in range(0,len(e),48):
                            wins[lo:lo+48]+=trial(net,mode,e[lo:lo+48],n,k,key+lo)
                    assert wins.max()<=reps and wins.min()>=0
                    w.writerow([split,mode,variant,seed,n,name,e.shape[1],budget,k,len(e),reps,int(wins.sum()),len(e)*reps,int((wins>0).sum()) if reps==4 else '',''.join(map(str,wins.tolist()))])
                    f.flush()
    os.replace(out.with_suffix('.partial'),out)
if __name__=='__main__':evaluate(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4])
