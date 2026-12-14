"""Single-attempt evaluation and matched diagnostics. No oracle query during sampling."""
from pathlib import Path
import time,csv,sys,json
from collections import defaultdict
import torch
from bridge import schedule
from ar import actor as ar_actor,ARMS as ar_arms
from credit import actor as parallel_actor,SEEDS,SAVE
from train import inputs,check,draw
from probe import logic_path
from logic import Formula
torch.set_num_threads(1)
ARMS=ar_arms+('group2','critic2')
VALID=(14,22,34)
MODE={a:(a.split('-')[0] if '-' in a else 'parallel') for a in ARMS}
def get(arm,s,j):
    d=torch.load(f'runs/{arm}-{s}-{j}.pt',weights_only=True,map_location='cpu')
    assert (d['arm'],d['seed'],d['batch'])==(arm,s,j)
    assert ('value' in d)==(arm.endswith('-ac') or arm=='critic2')
    model=parallel_actor(s,2) if MODE[arm]=='parallel' else ar_actor(arm,s)
    model.load_state_dict(d['actor'])
    assert all(p.isfinite().all() for p in model.parameters())
    return model.eval()

@torch.inference_mode()
def sample(net,mode,e,n,key,probe=False):
    b,k=len(e),n-1
    ix=torch.arange(b)
    a=inputs(e,n)
    ts=schedule('random',b,k,key)
    g=torch.Generator().manual_seed(key)
    x=torch.randint(2,(b,n),generator=g)
    if mode!='parallel':x.fill_(2)
    x[:,0]=0
    u=torch.rand(k,b,k,generator=g)
    site_u=torch.rand(k,b,generator=torch.Generator().manual_seed(key+500000000))
    states=[x.clone()];sites=[];selectors=[];values=[]
    for j in range(k):
        if mode=='parallel':
            lp=net(a,x,ts[:,j])
            assert (lp.exp().sum(-1)-1).abs().max()<.0001
            x[:,1:]=draw(lp,u[j])
        else:
            if mode=='order':
                site,z=net(a,x,ts[:,j],x==2)
                cdf=site.double().exp().cumsum(1)
                v=(cdf<=site_u[j,:,None]*cdf[:,-1:]).sum(1)
                if probe:
                    selectors.append(site.exp())
                    values.append(z.softmax(-1))
                lp=z[ix,v].log_softmax(-1)
            else:
                v=torch.full((b,),j+1)
                lp=net(a,x,ts[:,j],vertex=j+1)[:,0].log_softmax(-1)
            assert (x[ix,v]==2).all()
            x[ix,v]=draw(lp,u[j,ix,v-1])
            sites.append(v)
        states.append(x.clone())
    assert (x[:,0]==0).all() and (x<2).all()
    return check(x,e),torch.stack(states,1),sites,selectors,values

def diagnose(out,e,n,traces,rep,lo,mode):
    won,boards,sites,selectors,values=traces
    if mode=='parallel':
        u,v,b,c=e.unbind(-1)
        bad=(boards.gather(2,u[:,None,:].expand(-1,n,-1))==b[:,None,:])&(boards.gather(2,v[:,None,:].expand(-1,n,-1))==c[:,None,:])
        assert torch.equal(~bad[:,-1].any(1),won)
        inc=torch.zeros_like(boards)
        for idx in (u,v):inc.scatter_add_(2,idx[:,None,:].expand(-1,n,-1),bad.long())
        degree=(inputs(e,n)>=2).long().sum(-1)[:,1:]
        involved=inc[:,:-1,1:]>0
        changed=boards[:,1:,1:]!=boards[:,:-1,1:]
        def count(mask):
            return torch.zeros(len(e),n-1,n,dtype=torch.float64).scatter_add_(2,degree[:,None,:].expand_as(changed),mask.double())
        a,d=count(involved),count(~involved)
        matched=(a>0)&(d>0)
        def rate(mask,denom):return ((count(mask)/denom.clamp_min(1))*matched).sum((1,2))
        z=zip(matched.sum((1,2)).tolist(),rate(changed&involved,a).tolist(),rate(changed&~involved,d).tolist())
        for i,(k,both,clean) in enumerate(z):
            out['parallel'].append(dict(n=n,graph=i+lo,rep=rep,won=int(won[i]),groups=k,bad=both,clean=clean))
    else:
        choices=torch.stack(sites,1).tolist()
        if selectors:
            selectors=torch.stack(selectors,1).tolist()
            values=torch.stack(values,1).tolist()
        for i,c in enumerate(e.tolist()):
            f=Formula(n,c)
            z=boards[i].tolist()
            label,death,p=logic_path(f,z,choices[i],selectors[i] if selectors else [],values[i] if values else [])
            assert f.witness(z[-1])==bool(won[i])==(label=='solved')
            out['ar'].append(dict(n=n,graph=i+lo,rep=rep,outcome=label,first_dead=death))
            if p:out['choices'].append(dict(n=n,graph=i+lo,rep=rep,**p))

def evaluate(arm,s,j,data):
    folder=Path(f'scores/{arm}-{s}')
    folder.mkdir(exist_ok=True)
    target=folder/('scores.csv' if j==2400 else f'checkpoint{j}.csv')
    if target.exists():return
    model=get(arm,s,j)
    mode=MODE[arm]
    out=defaultdict(list)
    for size,ds in data.items():
        n=int(size)
        if j<2400 and n not in VALID and n!=24:continue
        for d,examples in ds.items():
            if j<2400 and n==24 and d!='dense':continue
            check_behavior=(j==2400 and d=='dense' and n in (24,40))
            e=torch.tensor(examples)
            for rep in range(4):
                key=(430000000 if n in VALID else 70000000)+1900000*s+30000*n+rep*100+5000*int(d=='sparse')
                for lo in range(0,len(e),48):
                    clauses=e[lo:lo+48]
                    trace=sample(model,mode,clauses,n,key+lo,check_behavior and rep==0)
                    ok=trace[0]
                    if check_behavior:diagnose(out,clauses,n,trace,rep,lo,mode)
                    out['scores'].append(dict(n=n,density=d,rep=rep,start=lo,calls=n-1,wins=int(ok.sum()),trials=len(ok),labels=''.join(map(str,ok.long().tolist()))))
    for name in sorted(out,key=lambda x:x=='scores'):
        path=target if name=='scores' else folder/(name+'.csv')
        rows=out[name]
        with open(path.with_suffix('.tmp'),'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
        path.with_suffix('.tmp').replace(path)

if __name__=='__main__':
    Path('scores').mkdir(exist_ok=True)
    inputs_data=json.loads(Path('formulas.json').read_text())
    jobs=[(a,s,j) for j in (2400,400,800,1200,1600,2000) for a in ARMS for s in SEEDS]
    if len(sys.argv)>1:
        partition=int(sys.argv[1])
        jobs=[job for i,job in enumerate(jobs) if i%2==partition]
    while jobs:
        for a,s,j in jobs.copy():
            p=Path(f'runs/{a}-{s}-{j}.pt')
            if p.exists() and time.time()-p.stat().st_mtime>2:
                start=time.monotonic()
                evaluate(a,s,j,inputs_data)
                jobs.remove((a,s,j))
                if j==2400 or len(jobs)%10==0:print(a,s,j,round(time.monotonic()-start,1),len(jobs),'remaining',flush=True)
                break
        else:time.sleep(5)
