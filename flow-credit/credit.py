"""Flow credit assignment study. The critic is used during on-policy training only."""
import csv,hashlib,time,math,sys
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
from mixed import stream, flow_rollout
from train import Net, inputs
from initialization import initialize_relations,initialize_editor
from flow_readout import ParallelFlow
torch.set_num_threads(1)
SEEDS=(11,23,47)
ARMS=('group0','group2','critic0','critic2')
LAMBDA=.90
SAVE=(0,400,800,1200,1600,2000,2400)

def actor(seed, half_life):
    torch.manual_seed(seed)
    backbone=initialize_relations(Net(),seed)
    return ParallelFlow(initialize_editor(backbone,half_life))

class Value(nn.Module):
    """Predict terminal validity from detached pre-action features, clock and horizon."""
    def __init__(self):
        super().__init__()
        self.head=nn.Sequential(nn.Linear(67,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias,-3.)
    def forward(self,h):
        return self.head(h).squeeze(-1)

def features(saved,ts):
    b,k=ts.shape
    h=torch.stack(saved,dim=1).detach()
    assert h.shape==(b,k,64)
    left=torch.arange(k,0,-1,dtype=h.dtype).expand(b,k)
    return torch.cat([h,torch.stack([ts,left/k,torch.full_like(ts,math.log(k))],dim=-1)],dim=-1)

@torch.no_grad()
def gae(value,terminal,lam=LAMBDA):
    assert value.size(0)==len(terminal)
    advantage=torch.cat([value[:,1:],terminal[:,None]],1)-value
    for t in range(value.size(1)-2,-1,-1):
        advantage[:,t]+=lam*advantage[:,t+1]
    return advantage

def fit(arm,seed):
    assert arm in ARMS
    base=Path('runs')/f'{arm}-{seed}'
    net=actor(seed,int(arm[-1])).train()
    bias=[layer.bias for layer in net.actor.layers]
    other=[v for v in net.parameters() if not any(v is u for u in bias)]
    opt=torch.optim.Adam([dict(params=other,lr=.00065),dict(params=bias,lr=.012)])
    use_value=arm.startswith('critic')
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
                hook=net.actor.head[0].register_forward_hook(capture)
            (states,act,old),ts,r=flow_rollout(net,'flow',a,e,key)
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
            # Identically zero-advantage trajectories make no contribution to either pass.
            keep=adv.ne(0).any(-1)
            updated=int(keep.any())
            err=0.
            if updated:
                s=states[keep].flatten(0,1)
                action=act[keep].flatten(0,1).unsqueeze(2)
                t=ts[keep].flatten()
                adj=a.repeat_interleave(8,0)[keep].repeat_interleave(k,0)
                target=adv[keep]
                prev=old[keep]
                for epoch in range(2):
                    lp=net(adj,s,t)
                    score=lp.gather(2,action).squeeze(2).sum(1).view(-1,k)
                    if epoch==0:
                        err=float((score.detach()-prev).abs().max())
                        assert err<.01,(j,err)
                    rho=(score-prev).exp()
                    loss=-torch.minimum(rho*target,rho.clamp(.8,1.2)*target).sum()/(b*k)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
            elapsed=round(time.monotonic()-start,2)
            w.writerow([j,n,int(r.sum()),mix,updated,b*k,hashlib.sha256(e.numpy().tobytes()).hexdigest()[:20],err,float(adv.square().mean().sqrt()),brier,vmean,vloss,elapsed])
            if j in SAVE:save(j)
            if j%25==0 or j==1:f.flush()
            if j%400==0 or j==25:print(arm,seed,j,elapsed,flush=True)
if __name__=='__main__':fit(sys.argv[1],int(sys.argv[2]))
