"""Fixed and learned order AR. Two estimators, one color entropy bonus."""
import csv,hashlib,time,sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from credit import Value,gae,features,SEEDS,SAVE
from train import inputs,Net,draw,check
from mixed import stream
from bridge import schedule
from actors import Choose
torch.set_num_threads(1)
ARMS=('fixed-grpo','fixed-ac','order-grpo','order-ac')

def actor(arm,seed):
    torch.manual_seed(seed)
    if arm.startswith('order'):
        # Initialize the selector to zero without changing the critic's RNG stream.
        net=Choose()
        torch.manual_seed(seed)
        Net()
        return net
    return Net()

@torch.no_grad()
def rollout(net,ordered,a,e,key):
    g,n,_=a.shape
    b,k=8*g,n-1
    t=schedule('random',b,k,key)
    x=torch.full((b,n),3,dtype=torch.long)
    x[:,0]=0
    adj=a.repeat_interleave(8,0)
    ix=torch.arange(b)
    u=torch.rand(k,b,generator=torch.Generator().manual_seed(key))
    site_draw=torch.rand(k,b,generator=torch.Generator().manual_seed(500000000+key))
    hist=[]
    for j in range(k):
        # Training computes all final queries so either critic can pool the board.
        if ordered:
            site,z=net(adj,x,t[:,j],x==3)
            cdf=site.double().exp().cumsum(1)
            v=(cdf<=site_draw[j,:,None]*cdf[:,-1:]).sum(1)
            site_score=site[ix,v]
        else:
            v=torch.full((b,),j+1)
            z=net(adj,x,t[:,j])
            site_score=0.
        assert (x[ix,v]==3).all()
        lp=z[ix,v].log_softmax(-1)
        y=draw(lp,u[j])
        score=site_score+lp[ix,y]
        hist.append((x,v,y,score))
        x=x.clone()
        x[ix,v]=y
    assert (x[:,0]==0).all() and (x<3).all()
    r=check(x,e.repeat_interleave(8,0)).view(g,8).float()
    return [torch.stack(z,1) for z in zip(*hist)],t,r

def fit(arm,seed):
    assert arm in ARMS
    base=Path('runs')/f'{arm}-{seed}'
    net=actor(arm,seed).train()
    ordered=arm.startswith('order')
    bias=[layer.bias for layer in net.layers]
    other=[v for v in net.parameters() if not any(v is u for u in bias)]
    opt=torch.optim.Adam([dict(params=other,lr=.00065),dict(params=bias,lr=.012)])
    use_value=arm.endswith('-ac')
    if use_value:
        value=Value()
        vopt=torch.optim.Adam(value.parameters(),lr=.001)
    def save(j):
        d={'actor':net.state_dict(),'batch':j,'seed':seed,'arm':arm}
        if use_value:d['value']=value.state_dict()
        torch.save(d,f'{base}-{j}.pt')
    start=time.monotonic()
    with open(f'{base}.csv','x',newline='') as f:
        w=csv.writer(f)
        w.writerow('batch n wins mixed updated nfe digest rescore_error advantage_rms brier vmean vloss elapsed'.split())
        save(0)
        for j,n,e,key in stream(seed):
            a=inputs(e,n)
            if use_value:
                saved=[]
                def capture(mod,x,out):
                    h=out.detach()
                    saved.append(torch.cat([h.mean(1),h.amax(1)],-1))
                hook=net.head[0].register_forward_hook(capture)
            (states,vertices,colors,old),ts,r=rollout(net,ordered,a,e,key)
            if use_value:hook.remove()
            b,k,_=states.shape
            assert b==64 and k==n-1 and torch.isfinite(old).all()
            mix=int(((r.sum(1)>0)&(r.sum(1)<8)).sum())
            brier=vmean=vloss=''
            if use_value:
                h=features(saved,ts)
                logits=value(h)
                with torch.no_grad():
                    v=logits.sigmoid()
                    adv=gae(v,r.flatten())
                    vmean=float(v.mean())
                    brier=float((v-r.reshape(-1,1)).square().mean())
                for epoch in range(2):
                    loss=F.binary_cross_entropy_with_logits(logits if not epoch else value(h),r.reshape(-1,1).expand(-1,k))
                    if not epoch:vloss=float(loss.detach())
                    vopt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(value.parameters(),1.,error_if_nonfinite=True)
                    vopt.step()
            else:
                adv=((r-r.mean(1,keepdim=True))/r.std(1,correction=0,keepdim=True).clamp_min(1e-8)).reshape(b,1).expand(b,k)
            assert not adv.requires_grad
            adj=a.repeat_interleave(8*k,0)
            s=states.flatten(0,1)
            idx=vertices.flatten()
            y=colors.flatten()
            ix=torch.arange(b*k)
            for epoch in range(2):
                if ordered:
                    site,z=net(adj,s,ts.flatten(),s==3)
                    lp=z[ix,idx].log_softmax(-1)
                    score=site[ix,idx]+lp[ix,y]
                else:
                    lp=net(adj,s,ts.flatten(),vertex=idx)[:,0].log_softmax(-1)
                    score=lp[ix,y]
                score=score.view(b,k)
                if epoch==0:
                    err=float((score.detach()-old).abs().max())
                    assert err<.01,(j,err)
                rho=(score-old).exp()
                loss=-torch.minimum(rho*adv,rho.clamp(.8,1.2)*adv).mean()
                loss=loss+.06*(lp.exp()*lp).sum(-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            elapsed=round(time.monotonic()-start,2)
            w.writerow([j,n,int(r.sum()),mix,1,b*k,hashlib.sha256(e.numpy().tobytes()).hexdigest()[:20],err,float(adv.square().mean().sqrt()),brier,vmean,vloss,elapsed])
            if j in SAVE:save(j)
            if j%25==0 or j==1:f.flush()
            if j%400==0 or j==25:print(arm,seed,j,elapsed,flush=True)
if __name__=='__main__':fit(sys.argv[1],int(sys.argv[2]))
