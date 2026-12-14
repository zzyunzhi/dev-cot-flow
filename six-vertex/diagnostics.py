"""Exact suffix sums, fixed critical parents, permutation checks and greedy agreement. Evaluation only."""
from train import *
from evaluate import dataset
@lru_cache(None)
def answers(tag,i):
    _,n,es=data()[tag][i]
    nbr=[set() for _ in range(n)]
    for u,v in es:nbr[u].add(v);nbr[v].add(u)
    x=[0]+[-1]*(n-1);out=[]
    def dfs(left):
        if not left:out.append(tuple(x));return
        v=max(left,key=lambda k:(len({x[j] for j in nbr[k] if x[j]>=0}),len(nbr[k])))
        used={x[j] for j in nbr[v]}
        for c in range(3):
            if c in used:continue
            x[v]=c;dfs(left-{v});x[v]=-1
    dfs(set(range(1,n)))
    assert out
    return np.array(out,np.int64)
@torch.inference_mode()
def diagnostic(seed):
    policies={mode:get(seed,mode) for mode in ('ar','entropy')}
    critical=[]
    for tag in ('six','eight','dense'):
        keys,n,edges=dataset(tag)
        for i,(key,e) in enumerate(zip(keys,edges)):
            sol=answers(tag,i)
            for j in range(4):
                _,ix,which=np.unique(sol[:,:j+1],axis=0,return_index=True,return_inverse=True)
                m=len(ix)
                parents=torch.tensor(sol[ix])
                parents[:,j+1:]=3
                viable=np.zeros((m,3),bool)
                viable[which,sol[:,j+1]]=True
                legal=np.ones((m,3),bool)
                for u,v in e.tolist():
                    if v==j+1 and u<=j:legal[np.arange(m),parents[:,u].numpy()]=False
                assert (legal|~viable).all()
                mask=(legal&~viable).any(1)
                if not mask.any():continue
                greedy=np.array([next(c for c in (0,2,1) if row[c]) for row in legal])
                picks={'greedy':greedy}
                for mode,net in policies.items():
                    a=inputs(e[None],n).expand(m,n,n)
                    picks[mode]=net(a,parents,torch.tensor([j/(n-1)]))[:,j+1].argmax(1).numpy()
                for mode,sel in picks.items():
                    keep=viable[np.arange(m),sel]
                    critical.append([seed,tag,key,j,mode,int(mask.sum()),int(keep[mask].sum()),
                                     int((sel[mask]==greedy[mask]).sum())])
    return critical
def save(name,fields,rows):
    with open(RUN/name,'w') as f:
        w=csv.writer(f);w.writerow(fields.split());w.writerows(rows)
@torch.inference_mode()
def consistency():
    rows=[];gen=torch.Generator().manual_seed(661)
    for mode,seed in itertools.product(MODES,SEEDS):
        net=get(seed,mode)
        for tag in ('six','eight','dense'):
            _,n,e=dataset(tag);a=inputs(e,n)
            x=torch.randint(3,a.shape[:2],generator=gen)
            x[:,0]=0
            if mode!='flow':x[:,n//2:]=3
            clue=torch.zeros_like(x);clue[:,0]=1
            p=torch.stack([torch.randperm(n,generator=gen) for _ in e])
            ix=torch.arange(len(e))
            b=a[ix[:,None,None],p[:,:,None],p[:,None,:]]
            expected=net(a,x,torch.tensor([.4]),clue)
            actual=net(b,x.gather(1,p),torch.tensor([.4]),clue.gather(1,p))
            err=(actual-expected[ix[:,None],p]).abs().max().item()
            assert err<.001,err
            rows.append([mode,seed,tag,len(e),err])
    save('permutation.csv','mode seed tag permutations max_error',rows)
if __name__=='__main__':
    consistency()
    res=[diagnostic(s) for s in SEEDS]
    save('critical.csv','seed tag key depth mode decisions viable same_as_greedy',sum(res,[]))
