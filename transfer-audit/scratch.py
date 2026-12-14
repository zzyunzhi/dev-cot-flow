"""Structured AR scratchpad. Write one unconstrained auxiliary symbol per free vertex,
then one answer per vertex. Only the final coloring is verified."""
import csv,sys,time,os
import numpy as np
import torch
from torch import nn
from train import Net,inputs,bank,RUN,draw,check
from bridge import schedule

class Draft(Net):
    def __init__(self):
        super().__init__()
        self.scratch=nn.Embedding(4,32,padding_idx=3)
        self.phase=nn.Embedding(2,32)
        nn.init.zeros_(self.phase.weight)
    def forward(self,a,x,t,draft,phase,vertex):
        clue=torch.zeros_like(x);clue[:,0]=1
        h=self.color(x)+self.clue(clue)+self.clock(t.reshape(-1,1,1))
        h=h+self.scratch(draft)+self.phase(phase)[:,None,:]
        for j,layer in enumerate(self.layers):
            h=layer(h,a,vertex if j==len(self.layers)-1 else None)
        return self.head(h)

@torch.no_grad()
def collect(net,a,e,key):
    b=len(e)*8
    n=a.size(1);k=n-1
    ts=schedule('random',b,2*k,key)
    gen=torch.Generator().manual_seed(key)
    noise=torch.rand(2*k,b,generator=gen)
    x=torch.full((b,n),3);d=x.clone();x[:,0]=0
    adj=a.repeat_interleave(8,0)
    rows=[]
    for j in range(2*k):
        site=j%k+1
        phase=torch.full((b,),int(j>=k))
        lp=net(adj,x,ts[:,j],d,phase,site)[:,0].log_softmax(-1)
        tok=draw(lp,noise[j])
        rows.append((x,d,tok,lp[torch.arange(b),tok]))
        if j<k:
            d=d.clone();d[:,site]=tok
        else:
            x=x.clone();x[:,site]=tok
    assert (x[:,0]==0).all() and (x<3).all() and (d[:,0]==3).all() and (d[:,1:]<3).all()
    ok=check(x,e.repeat_interleave(8,0)).view(-1,8).float()
    return [torch.stack(v,1) for v in zip(*rows)],ts,ok

def fit(seed):
    stem=RUN/f'scratch-{seed}'
    if (RUN/f'scratch-{seed}-2400.pt').exists():return
    torch.manual_seed(seed)
    net=Draft()
    bias=[v for k,v in net.named_parameters() if k.endswith('.bias') and v.ndim==2]
    other=[v for v in net.parameters() if not any(v is u for u in bias)]
    opt=torch.optim.Adam([dict(params=other,lr=.00065),dict(params=bias,lr=.012)])
    pool=bank()
    draws=np.random.default_rng(409100+seed).integers(len(pool),size=(2400,8))
    start=time.perf_counter()
    with open(f'{stem}.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('batch wins mixed maxerr elapsed'.split())
        for j,ids in enumerate(draws,1):
            e=pool[ids];a=inputs(e,6)
            (x,d,tok,old),ts,r=collect(net,a,e,3470000+seed*50000+j)
            adv=((r-r.mean(1,keepdim=True))/r.std(1,correction=0,keepdim=True).clamp_min(1e-8)).view(-1,1)
            mix=int(((r.sum(1)>0)&(r.sum(1)<8)).sum())
            b,k,n=x.shape
            step=torch.arange(k).repeat(b)
            for epoch in range(2):
                z=net(a.repeat_interleave(8*k,0),x.flatten(0,1),ts.flatten(),d.flatten(0,1),step//5,step%5+1)
                lp=z[:,0].log_softmax(-1)
                score=lp[torch.arange(b*k),tok.flatten()].view(b,k)
                if not epoch:
                    err=float((score.detach()-old).abs().max());assert err<.01
                ratio=(score-old).exp()
                loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
                loss=loss+.06*(lp.exp()*lp).sum(-1).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            w.writerow([j,int(r.sum()),mix,err,round(time.perf_counter()-start,3)])
            if j%100==0:f.flush()
            if j%600==0:print('scratch',seed,j,round(time.perf_counter()-start,2),flush=True)
            if j in (1200,2400):
                p=f'{stem}-{j}.pt'
                torch.save(net.state_dict(),p+'.tmp')
                os.replace(p+'.tmp',p)
if __name__=='__main__':fit(int(sys.argv[1]))
