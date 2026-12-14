"""Learn a joint distribution over a vertex and its new color. No legality features."""
import sys,time,csv,torch,numpy as np
from train import Net,bank,inputs,jump_logp,draw,check,RUN
from bridge import schedule
from torch import nn

class Choose(Net):
    def __init__(self):
        super().__init__()
        self.site=nn.Linear(32,1,bias=False)
        nn.init.zeros_(self.site.weight)
    def forward(self,a,x,t,allowed):
        clue=torch.zeros_like(x);clue[:,0]=1
        h=self.color(x)+self.clue(clue)+self.clock(t.reshape(-1,1,1))
        for layer in self.layers:h=layer(h,a)
        h=self.head[0](h)
        site=self.site(h).squeeze(-1).masked_fill(~allowed,-torch.inf).log_softmax(-1)
        return site,self.head[1](h)

def color(z,x,ids,mode):
    ix=torch.arange(len(x))
    choice=z[ix,ids]
    if mode in ('order','mean'):return choice.log_softmax(-1)
    return jump_logp(choice,x[ix,ids],.2)

def load(seed,mode):
    net=Choose()
    net.load_state_dict(torch.load(RUN/f'{mode}-{seed}-2400.pt',weights_only=True))
    return net.eval()

@torch.no_grad()
def rollout(net,mode,adj,e,key,group=8,how='learned',steps=None):
    n=adj.size(1);k=steps or n-1;b=len(e)*group
    assert mode in ('order','mean','once','revise') and (k==n-1 or mode=='revise')
    ts=schedule('mean' if mode=='mean' else 'random',b,k,key)
    g=torch.Generator().manual_seed(key)
    if group==1 or mode not in ('order','mean'):x=torch.randint(3,(len(e),n),generator=g)
    else:x=torch.full((len(e),n),3)
    if mode in ('order','mean'):x.fill_(3)
    x[:,0]=0;x=x.repeat_interleave(group,0)
    a=adj.repeat_interleave(group,0)
    ix=torch.arange(b)
    if group==1 or mode not in ('order','mean'):noise=torch.rand(k,b,n-1,generator=g)
    else:noise=torch.rand(k,b,1,generator=g)
    u=torch.rand(k,b,generator=torch.Generator().manual_seed(500000000+key))
    allowed=torch.ones_like(x,dtype=torch.bool);allowed[:,0]=False
    hist=[]
    for j in range(k):
        site,z=net(a,x,ts[:,j],allowed)
        if how=='fixed':
            v=torch.full((b,),j+1)
        else:
            if how=='uniform':site=torch.zeros_like(site).masked_fill(~allowed,-torch.inf).log_softmax(-1)
            elif how=='reverse':site=(-site).masked_fill(~allowed,-torch.inf).log_softmax(-1)
            else:assert how=='learned'
            cdf=site.double().exp().cumsum(1)
            v=(cdf<=u[j,:,None]*cdf[:,-1:]).sum(1)
        assert allowed[ix,v].all()
        lp=color(z,x,v,mode)
        eps=noise[j,:,0] if noise.size(-1)==1 else noise[j,ix,v-1]
        y=draw(lp,eps)
        joint=site[ix,v]+lp[ix,y]
        hist.append((x,allowed,v,y,joint))
        x=x.clone();x[ix,v]=y
        if mode!='revise':
            allowed=allowed.clone();allowed[ix,v]=False
    assert (x[:,0]==0).all() and (x<3).all()
    ok=check(x,e.repeat_interleave(group,0)).view(len(e),group).float()
    return tuple(torch.stack(z,1) for z in zip(*hist)),ts,ok,x

def fit(mode,seed):
    stem=RUN/f'{mode}-{seed}'
    if (RUN/f'{mode}-{seed}-4800.pt').exists():return
    torch.manual_seed(seed)
    net=Choose()
    bias=[v for k,v in net.named_parameters() if k.endswith('.bias') and v.ndim==2]
    other=[v for v in net.parameters() if not any(v is u for u in bias)]
    opt=torch.optim.Adam([dict(params=other,lr=.00065),dict(params=bias,lr=.012)])
    pool=bank()
    draws=np.random.default_rng(409100+seed).integers(len(pool),size=(2400 if mode=='mean' else 4800,8))
    torch.save(net.state_dict(),f'{stem}-0.pt')
    start=time.perf_counter()
    with open(f'{stem}.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('batch wins mixed maxerr site_grad elapsed'.split())
        for j,ind in enumerate(draws,1):
            e=pool[ind];a=inputs(e,6)
            (states,allowed,v,y,old),ts,r,_=rollout(net,mode,a,e,3470000+seed*50000+j)
            adv=((r-r.mean(1,keepdim=True))/r.std(1,correction=0,keepdim=True).clamp_min(1e-8)).view(-1,1)
            mix=int(((r.sum(1)>0)&(r.sum(1)<8)).sum())
            b,k,n=states.shape
            s=states.flatten(0,1);ids=v.flatten();ix=torch.arange(b*k)
            for epoch in range(2):
                site,z=net(a.repeat_interleave(8*k,0),s,ts.flatten(),allowed.flatten(0,1))
                lp=color(z,s,ids,mode)
                score=(site[ix,ids]+lp[ix,y.flatten()]).view(b,k)
                if epoch==0:
                    err=float((score.detach()-old).abs().max());assert err<.01
                ratio=(score-old).exp()
                loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
                # Same conditional color entropy term as fixed AR. No entropy bonus for site choice.
                if mode in ('order','mean'):loss=loss+.06*(lp.exp()*lp).sum(-1).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                if not epoch:norm=float(net.site.weight.grad.norm())
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                if mix or mode in ('order','mean'):opt.step()
            w.writerow([j,int(r.sum()),mix,err,norm,round(time.perf_counter()-start,3)])
            if j in [100,200,400,600,900,1200,1600,2000,2400,3000,3600,4200,4800]:
                part=f'{stem}-{j}.pt'
                torch.save(net.state_dict(),part+'.tmp')
                import os
                os.replace(part+'.tmp',part)
            if j%100==0:f.flush()
            if j%600==0:print(mode,seed,j,round(time.perf_counter()-start),flush=True)

if __name__=='__main__':fit(sys.argv[1],int(sys.argv[2]))
