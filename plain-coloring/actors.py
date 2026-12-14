"""Learn a joint distribution over a vertex and its new color. No legality features."""
import sys,time,csv,torch,numpy as np
from train import Net,bank,inputs,draw,check,RUN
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
    raise ValueError(mode)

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
