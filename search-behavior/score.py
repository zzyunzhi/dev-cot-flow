"""Matched final-board scores and post-hoc behavioral probes. No search-time verifier."""
import csv, json, random, time, sys
from pathlib import Path
from contextlib import ExitStack
import torch
from train import inputs, check, draw
from bridge import schedule
from measure import trial
from ar import actor as ar_actor, ARMS as AR_ARMS, SEEDS
from credit import actor as flow_actor
from oracle import Feasible

ARMS=('group2','critic2')+AR_ARMS
PANELS={'original':[(24,'fresh.json'),(40,'forty.json')],
        'replication':[(n,f'new-{n}.json') for n in (24,40)],
        'validation':[(n,f'val-{n}.json') for n in (14,22,34)],
        'sizes':[(n,f'panel-{n}.json') for n in (12,16,20,28,32,36)],
        'strip':[(n,None) for n in (12,24,40)]}
OFFSET=dict(validation=430000000,original=70000000,replication=590000000,sizes=70000000,strip=890000000)
HEADERS={'scores':'suite n density calls rep first_graph graphs wins results',
         'ar':'n graph rep outcome first_dead',
         'edit':'n graph rep valid ever initial last_conflicts changed sites matched_count bad_change_sum clean_change_sum',
         'selector':'n graph rep call blanks forced picked_forced uniform_forced risk_selected risk_uniform'}
def mode(arm):return arm.split('-')[0] if arm in AR_ARMS else 'flow'
def load(arm,seed,j=2400):
    d=torch.load(f'runs/{arm}-{seed}-{j}.pt',map_location='cpu',weights_only=True)
    assert (d['arm'],d['seed'],d['batch'])==(arm,seed,j)
    assert ('value' in d)==(arm=='critic2' or arm.endswith('-ac'))
    net=flow_actor(seed,2) if mode(arm)=='flow' else ar_actor(arm,seed)
    net.load_state_dict(d['actor'])
    assert all(p.isfinite().all() for p in net.parameters())
    return net.eval()
def strip(n):
    edges=[(i,j) for i in range(n) for j in (i+1,i+2) if j<n]
    gen=random.Random(7712300+n)
    out={'natural':[],'shuffled':[]}
    for i in range(48):
        p=[0]+gen.sample(range(1,n),n-1)
        out['natural'].append((i,n,edges))
        out['shuffled'].append((i,n,[(p[u],p[v]) for u,v in edges]))
    return out
@torch.inference_mode()
def trace(net,kind,e,n,key,capture):
    b,k=len(e),n-1
    ix=torch.arange(b)
    a=inputs(e,n)
    times=schedule('random',b,k,key)
    gen=torch.Generator().manual_seed(key)
    x=torch.randint(3,(b,n),generator=gen)
    x[:,0]=0
    if kind!='flow':x[:,1:]=3
    u=torch.rand(k,b,k,generator=gen)
    r=torch.rand(k,b,generator=torch.Generator().manual_seed(key+500000000))
    boards=[x.clone()]
    sites,selectors,colors=[],[],[]
    for j in range(k):
        if kind=='flow':
            lp=net(a,x,times[:,j])
            assert torch.isfinite(lp).all() and (lp.exp().sum(-1)-1).abs().max()<.0001
            x[:,1:]=draw(lp,u[j])
        else:
            if kind=='order':
                site,z=net(a,x,times[:,j],x==3)
                cdf=site.double().exp().cumsum(1)
                ids=(cdf<=r[j,:,None]*cdf[:,-1:]).sum(1)
                if capture:
                    selectors.append(site.exp())
                    colors.append(z.softmax(-1))
                lp=z[ix,ids].log_softmax(-1)
            else:
                ids=torch.full((b,),j+1)
                lp=net(a,x,times[:,j],vertex=j+1)[:,0].log_softmax(-1)
            assert (x[ix,ids]==3).all()
            x[ix,ids]=draw(lp,u[j,ix,ids-1])
            sites.append(ids)
        boards.append(x.clone())
    assert (x[:,0]==0).all() and (x<3).all()
    return check(x,e),torch.stack(boards,1),sites,selectors,colors

def edit_stats(boards,e,win):
    b,m,n=boards.shape
    assert m==n
    left,right=e.unbind(-1)
    l=left[:,None,:].expand(-1,n,-1)
    r=right[:,None,:].expand(-1,n,-1)
    conflicts=boards.gather(2,l)==boards.gather(2,r)
    incident=torch.zeros_like(boards)
    incident.scatter_add_(2,l,conflicts.long())
    incident.scatter_add_(2,r,conflicts.long())
    invalid=conflicts.any(-1)
    assert torch.equal(~invalid[:,-1],win)
    changes=boards[:,1:,1:]!=boards[:,:-1,1:]
    bad=incident[:,:-1,1:]>0
    degree=(inputs(e,n)==1).long().sum(-1)[:,1:]
    deg=degree[:,None,:].expand_as(changes)
    def totals(mask):
        return torch.zeros((b,n-1,n),dtype=torch.float64).scatter_add_(2,deg,mask.double())
    bc,cc=totals(bad),totals(~bad)
    mixed=(bc>0)&(cc>0)
    def weighted(mask,count):
        return ((totals(mask)/count.clamp_min(1))*mixed).sum((1,2))
    return list(zip(win.long().tolist(),(~invalid).any(1).long().tolist(),(~invalid[:,0]).long().tolist(),
                    conflicts[:,-1].sum(-1).tolist(),changes.sum((1,2)).tolist(),[(n-1)**2]*b,
                    mixed.sum((1,2)).tolist(),weighted(bad&changes,bc).tolist(),weighted((~bad)&changes,cc).tolist()))

def diagnostic(net,kind,e,n,key,rep,lo,rows):
    win,boards,sites,sel,col=trace(net,kind,e,n,key,rep==0)
    if rep==0 and lo==0:
        assert torch.equal(win,trial(net,kind,e,n,n-1,key,'random'))
    if kind=='flow':
        for i,stats in enumerate(edit_stats(boards,e,win)):
            rows['edit'].writerow([n,lo+i,rep,*stats])
    else:
        paths=boards.tolist()
        choices=torch.stack(sites,1).tolist()
        if sel:
            sel=torch.stack(sel,1).tolist()
            col=torch.stack(col,1).tolist()
        for i,edges in enumerate(e.tolist()):
            judge=Feasible(n,edges)
            outcome,death=judge.classify(paths[i],choices[i],bool(win[i]))
            rows['ar'].writerow([n,lo+i,rep,outcome,death if not win[i] else ''])
            if sel:
                z=judge.selector_probe(paths[i],death,sel[i],col[i])
                if z:rows['selector'].writerow([n,lo+i,rep,*z])
    return win

def score(arm,seed):
    path=Path(f'scores/{arm}-{seed}')
    path.mkdir(exist_ok=True)
    if (path/'scores.csv').exists():return
    net=load(arm,seed)
    kind=mode(arm)
    names=['scores']+(['edit'] if kind=='flow' else ['ar'])+(['selector'] if kind=='order' else [])
    with ExitStack() as stack:
        rows={}
        for name in names:
            f=stack.enter_context(open(path/(name+'.tmp'),'w',newline=''))
            rows[name]=csv.writer(f)
            rows[name].writerow(HEADERS[name].split())
        for suite,panels in PANELS.items():
            for n,file in panels:
                data=strip(n) if file is None else json.loads(Path(file).read_text())
                for d,graphs in data.items():
                    assert all(g[0]==i and g[1]==n for i,g in enumerate(graphs))
                    edges=torch.tensor([g[2] for g in graphs])
                    for rep in range(4):
                        key=OFFSET[suite]+1900000*seed+30000*n+rep*100+5000*int(d=='sparse')
                        for lo in range(0,len(edges),48):
                            e=edges[lo:lo+48]
                            if suite=='original' and d=='dense':
                                ok=diagnostic(net,kind,e,n,key+lo,rep,lo,rows)
                            else:ok=trial(net,kind,e,n,n-1,key+lo,'random')
                            rows['scores'].writerow([suite,n,d,n-1,rep,lo,len(e),int(ok.sum()),''.join(map(str,ok.long().tolist()))])
    for name in reversed(names):(path/(name+'.tmp')).replace(path/(name+'.csv'))
if __name__=='__main__':
    Path('scores').mkdir(exist_ok=True)
    todo=[(a,s) for a in ARMS for s in SEEDS]
    while todo:
        for a,s in todo.copy():
            model=Path(f'runs/{a}-{s}-2400.pt')
            if model.exists() and time.time()-model.stat().st_mtime>2:
                start=time.monotonic()
                score(a,s)
                print(a,s,round(time.monotonic()-start,2),flush=True)
                todo.remove((a,s))
                break
        else:time.sleep(4)
