"""One final board per trial. Averages count each independent trial individually."""
import torch, csv, json, time, sys, math
from pathlib import Path
from mixed import create, draw, schedule, check, inputs, CHECKPOINTS
torch.set_num_threads(1)
TEST_SIZES=(12,16,20,24,28,32,36,40)
BUDGETS=(5,10,20,40,80,160,320)
SEEDS=(11,23,47)
def panel(n,density):
    name='fresh.json' if n==24 else 'forty.json' if n==40 else f'panel-{n}.json'
    rr=json.loads(Path(name).read_text())[density]
    assert all(r[1]==n and r[0]==i for i,r in enumerate(rr))
    return torch.tensor([r[2] for r in rr],dtype=torch.long)
def load(mode,seed,step,group):
    path={'mixed':'runs','six':'baselines','even':'deterministic/runs'}[group]
    state=torch.load(f'{path}/{mode}-{seed}-{step}.pt',weights_only=True,map_location='cpu')
    limits=state.pop('log_bounds',None)
    assert limits is None or limits.tolist()==[-math.inf,math.inf]
    assert all(t.isfinite().all() for t in state.values())
    net=create(mode,seed)
    net.load_state_dict(state)
    return net.eval()
@torch.inference_mode()
def trial(net,mode,e,n,k,key,rule):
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
            x[ix,ids]=draw(z[ix,ids].log_softmax(-1),u[j,ix,ids-1])
        elif mode=='fixed':
            lp=net(a,x,t[:,j],vertex=j+1)[:,0].log_softmax(-1)
            x[:,j+1]=draw(lp,u[j,:,j])
        else:
            assert mode=='flow'
            lp=net(a,x,t[:,j])
            assert torch.isfinite(lp).all()
            assert (lp.exp().sum(-1)-1.).abs().max()<.0001
            x[:,1:]=draw(lp,u[j])
    assert (x[:,0]==0).all() and (x<3).all()
    return check(x,e)

def evaluate(mode,seed,group,kind):
    assert kind in ('heat','match','curve')
    if kind=='heat':assert mode=='flow'
    if kind=='heat':assert group in ('mixed','even')
    assert group!='even' or mode=='flow'
    path=Path('test')/f'{kind}-{group}-{mode}-{seed}.csv'
    path.parent.mkdir(exist_ok=True)
    assert not path.exists()
    rule='mean' if group=='even' else 'random'
    start=time.monotonic()
    with open(str(path)+'.partial','w',newline='') as file:
        w=csv.writer(file)
        w.writerow('experiment training mode seed batch timing panel vertices edges nfe graphs repetitions valid trials graph_counts'.split())
        for step in (CHECKPOINTS if kind=='curve' else [2400]):
            net=load(mode,seed,step,group)
            for n in (TEST_SIZES if kind=='heat' or (kind=='match' and group!='six') else [24] if kind=='curve' else [24,40]):
                densities=['dense','sparse'] if kind=='match' and n in [24,40] else ['dense']
                for density in densities:
                    edges=panel(n,density)
                    for k in (BUDGETS if kind=='heat' else [n-1]):
                        wins=torch.zeros(len(edges),dtype=torch.int)
                        repeats=1 if kind in ('heat','curve') else 4
                        for rep in range(repeats):
                            key=70000000+1900000*seed+30000*n+rep*100+5000*int(density=='sparse')
                            for lo in range(0,len(edges),48):
                                wins[lo:lo+48]+=trial(net,mode,edges[lo:lo+48],n,k,key+lo,rule)
                        assert wins.min()>=0 and wins.max()<=repeats
                        w.writerow([kind,group,mode,seed,step,rule,density,n,edges.shape[1],k,len(edges),repeats,int(wins.sum()),len(edges)*repeats,''.join(map(str,wins.tolist()))])
                        file.flush()
            print(kind,group,mode,seed,step,round(time.monotonic()-start,2),flush=True)
    Path(str(path)+'.partial').rename(path)
if __name__=='__main__':evaluate(sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4])
