"""Full attention. Three sampling rules, with identical actor backbones within a task."""
from domains import *
from torch import nn
from torch.nn import functional as F
class Block(nn.Module):
    def __init__(self,roles):
        super().__init__()
        self.qkv=nn.Linear(32,96)
        self.o=nn.Linear(32,32)
        self.bias=nn.Parameter(torch.zeros(roles,4))
        self.ln=nn.LayerNorm(32)
        self.ff=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
    def forward(self,h,rel):
        b,n,d=h.shape
        q,k,v=self.qkv(self.ln(h)).view(b,n,3,4,8).permute(2,0,3,1,4).unbind()
        scores=q@k.transpose(-1,-2)/math.sqrt(8)+self.bias[rel].permute(0,3,1,2)
        ctx=scores.softmax(-1)@v
        h=h+self.o(ctx.transpose(1,2).reshape_as(h))
        return h+self.ff(h)
def clause_features(x,e,aux):
    # Index an embedding by the sign of this literal and the unordered pair
    # of (sign, current value) types at the other two variables in the clause.
    # All 42 types are exchangeably initialized. No legality mask or unit flag.
    b,n=x.shape
    signs=e%2
    values=x.gather(1,aux.flatten(1)).view_as(e)
    r=3*signs+values
    u=r.roll(1,2);v=r.roll(-1,2)
    h=torch.maximum(u,v)
    idx=aux*42+signs*21+h*(h+1)//2+torch.minimum(u,v)
    return torch.zeros(b,n*42).scatter_add_(1,idx.flatten(1),torch.ones(b,idx.size(1)*3)).view(b,n,42)
class Model(nn.Module):
    def __init__(self,task,rule,seed):
        super().__init__()
        torch.manual_seed(seed)
        k=self.k=K[task]
        self.task=task
        self.rule=rule
        self.color=nn.Embedding(k+1,32)
        self.clue=nn.Embedding(2,32)
        self.clock=nn.Linear(1,32)
        if task in ('sat','sum'):self.proj=nn.Linear(42 if task=='sat' else 3,32,bias=False)
        self.layers=nn.ModuleList([Block({'sudoku':7,'sat':3,'sum':2}[task]) for _ in range(2)])
        self.norm=nn.LayerNorm(32)
        self.head=nn.Linear(32,k)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        gen=torch.Generator().manual_seed(971004+seed)
        for layer in self.layers:nn.init.xavier_uniform_(layer.bias,generator=gen)
        if rule=='order':
            self.site=nn.Linear(32,1,bias=False)
            nn.init.zeros_(self.site.weight)
        if rule=='nar':
            stay=(1+(k-1)*2**(-.5))/k
            nn.init.constant_(self.head.bias, math.log(-math.log(stay)/(k-1)))
    def forward(self,batch,x,t):
        b,n=x.shape
        rel,e,aux=batch
        h=self.color(x)+self.clue.weight[0]
        if self.task=='sudoku':
            digits=self.color.weight[:9]+self.clue.weight[1]
            h=torch.cat((h,digits.expand(b,-1,-1)),dim=1)
        elif self.task=='sum':h=h+self.proj(aux)
        else:h=h+self.proj(clause_features(x,e,aux))
        h=h+self.clock(t.view(-1,1,1))
        for layer in self.layers:h=layer(h,rel)
        h=self.norm(h[:,:n])
        z=self.head(h)
        site=None
        if self.rule=='order':
            site=self.site(h).squeeze(-1).masked_fill(x!=self.k,-torch.inf).log_softmax(1)
        if self.rule=='nar':
            here=x[:,:,None]
            lam=z.exp().scatter(-1,here,0.).sum(-1,keepdim=True)
            lp=z-lam.log()+(-torch.expm1(-lam)).log()
            z=lp.scatter(-1,here,-lam)
        return site,z
def draw(lp,u):
    return (lp.exp().cumsum(-1)[...,:-1]<=u.unsqueeze(-1)).sum(-1)
@torch.no_grad()
def play(net,base,n,key,count,keep=False):
    task,rule,k=net.task,net.rule,net.k
    g=len(base[0]);b=g*count
    ix=torch.arange(b)
    batch=repeat(base,count)
    time=torch.rand((b,n),generator=torch.Generator().manual_seed(key+300000000)).sort(1).values
    xu=torch.Generator().manual_seed(key+160000000)
    if rule=='nar':x=torch.randint(k,(g,n),generator=xu).repeat_interleave(count,0)
    else:x=torch.full((b,n),k,dtype=torch.long)
    u=torch.rand((n,b,n),generator=torch.Generator().manual_seed(key))
    loc=torch.rand((n,b),generator=torch.Generator().manual_seed(key+500000000))
    data=[]
    for j in range(n):
        site,z=net(batch,x,time[:,j])
        if rule=='nar':
            y=draw(z,u[j])
            if keep:
                score=z.gather(2,y[:,:,None]).squeeze(2).sum(1)
                data.append((x,y,score))
            x=y
        else:
            if rule=='order':
                cdf=site.double().exp().cumsum(1)
                v=(cdf<=loc[j,:,None]*cdf[:,-1:]).sum(1)
                val=site[ix,v]
            else:
                v=torch.full((b,),j,dtype=torch.long)
                val=0.
            lp=z[ix,v].log_softmax(-1)
            y=draw(lp,u[j,ix,v])
            if keep:data.append((x,v,y,val+lp[ix,y]))
            x=x.clone()
            x[ix,v]=y
    assert (x<k).all()
    rewards=check(task,x,batch).view(g,count)
    if not keep:return rewards,x
    return rewards.float(),time,[torch.stack(a,1) for a in zip(*data)]
