"""Post-hoc action values for the frozen, entropy-regularized AR actor.
Two matched critics see identical six-vertex blocks. In every group of four
batches one critic gets a fresh unfiltered G(24,55) batch in a random slot
and the other gets another six-vertex batch. No partial checks or solutions.
"""
from train import *
from copy import deepcopy

class ActionValue(Net):
    def __init__(self,actor):
        super().__init__()
        self.load_state_dict(actor.state_dict())
        self.order = nn.Linear(1,32,bias=False)
        nn.init.zeros_(self.order.weight)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias, 1.)

    def forward(self,a,x,j):
        b,n=x.shape
        rank=torch.arange(n).float()/(n-1)
        clue=torch.zeros_like(x)
        clue[:,0]=1
        t=(j-1)/(n-1)
        h=self.color(x)+self.clue(clue)+self.clock(t[:,None,None])+self.order(rank[:,None])
        for layer in self.layers:
            h=layer(h,a)
        z=self.head(h[torch.arange(b),j]).double()
        # A last action still needs to be valid, so count the candidate in the horizon.
        return F.logsigmoid(z)*(n-j)[:,None]

def pathq(seed,size):
    return RUN/f'qnet-{seed}-{size}.pt'

def loadq(seed,size,actor):
    q=ActionValue(actor)
    q.load_state_dict(torch.load(pathq(seed,size),weights_only=True))
    return q.eval()

@torch.no_grad()
def batch(actor,gen,n):
    b=64
    if n==6:
        e=bank()[torch.randint(len(bank()),(b,),generator=gen)]
    else:
        pairs=torch.triu_indices(n,n,offset=1).T
        # Random keys give a uniform sample of 55 distinct edges per graph.
        select=torch.rand((b,len(pairs)),generator=gen,dtype=torch.float64).topk(55,dim=1).indices
        select=select.sort(1).values
        assert not any(tuple(r.tolist()) in excluded() for r in select)
        e=pairs[select]
    a=inputs(e,n)
    idx=torch.arange(b)
    choice=torch.randint(1,n,(b,),generator=gen)
    c=torch.randint(3,(b,),generator=gen)
    x=torch.full((b,n),3)
    x[:,0]=0
    for j in range(1,n):
        lp=actor(a,x,torch.tensor([(j-1)/(n-1)]))[:,j].log_softmax(-1)
        y=draw(lp,torch.rand(b,generator=gen))
        x[:,j]=torch.where(choice==j,c,y)
    r=check(x,e)
    assert (x[idx,choice]==c).all()
    s=x.masked_fill(torch.arange(n)[None,:]>=choice[:,None],3)
    return a,s,choice,c,r

@lru_cache(None)
def excluded():
    ix={tuple(p):j for j,p in enumerate(torch.triu_indices(24,24,offset=1).T.tolist())}
    return {tuple(sorted(ix[tuple(sorted(p))] for p in edges))
            for tag in ['dense','hard16'] for _,_,edges in data()[tag]}

def trainq(seed):
    torch.manual_seed(10001+seed)
    actor=get(seed,'entropy').requires_grad_(False)
    small=ActionValue(actor)
    models=[small,deepcopy(small)]
    opts=[torch.optim.Adam(m.parameters(),lr=.00035) for m in models]
    g=torch.Generator().manual_seed(seed+750000)
    big=torch.Generator().manual_seed(seed+850000)
    slots=np.random.default_rng(7700+seed).integers(4,size=600)
    start=time.perf_counter()
    with open(RUN/f'qlearn-{seed}.csv','w') as f:
        w=csv.writer(f)
        w.writerow('batch mode n positives nll'.split())
        for k in range(2400):
            standard=batch(actor,g,6)
            extra=batch(actor,big,24) if slots[k//4]==k%4 else standard
            for mode,model,opt,trial in zip(['six','mixed'],models,opts,[standard,extra]):
                a,x,j,c,r=trial
                l=model(a,x,j)[torch.arange(len(c)),c]
                loss=-torch.where(r,l,torch.log(-torch.expm1(l))).mean()
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                w.writerow([k+1,mode,x.shape[1],int(r.sum()),float(loss.detach())])
            if (k+1)%300==0:
                f.flush()
                print(seed,k+1,round(time.perf_counter()-start,1),flush=True)
    for mode,model in zip(['six','mixed'],models):
        torch.save(model.state_dict(),pathq(seed,mode))

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(trainq,SEEDS))
