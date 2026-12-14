"""Independent checks of the clock features, single-query policy and future viability."""
import csv,torch,numpy as np
from train import inputs,SEEDS,get,bank,action_logp,draw
from fixed_ar import rollout
from reach import auditor
from compare import DATA
from bridge import schedule
from deadline import clock
from pathlib import Path

def check_policy(net,mode,s):
    ids=bank()[:8];a=inputs(ids,6)
    net.double()
    # Double-precision replay from the clue, reconstruct every input and use the full output head.
    torch.set_default_dtype(torch.float64)
    key=75821+s
    (states,actions,old),ts,reward=rollout(net,mode,a,ids,key,'random')
    g=torch.Generator().manual_seed(key)
    noise=torch.rand(5,64,1,generator=g)
    independent=torch.rand((64,5),generator=torch.Generator().manual_seed(key+300000000)).sort(1).values
    assert torch.equal(independent,ts)
    adj=a.repeat_interleave(8,0)
    x=torch.full((64,6),3);x[:,0]=0
    logps=[]
    for j in range(5):
        assert torch.equal(x,states[:,j]) and (x[:,j+1:]==3).all()
        logits=net(adj,x.clone(),ts[:,j])[:,j+1]
        lp=logits.log_softmax(-1)
        logps.append(lp)
        y=(lp.exp().cumsum(1)[:,:2]<=noise[j]).sum(1)
        assert torch.equal(y,actions[:,j,0])
        x[:,j+1]=y
    assert (x[:,0]==0).all()
    assert all(bool(reward[i//8,i%8])==all(x[i,u]!=x[i,v] for u,v in ids[i//8]) for i in range(64))
    reference=torch.stack(logps,1)
    batched=action_logp(net,a.repeat_interleave(40,0),states.reshape(-1,6),ts.flatten(),mode,torch.arange(5).repeat(64),.2).view(64,5,3)
    def objective(lp):
        adv=((reward-reward.mean(1,keepdim=True))/reward.std(1,correction=0,keepdim=True).clamp_min(1e-8)).reshape(64,1)
        score=lp.gather(2,actions).squeeze(2)
        assert torch.allclose(score,old,atol=1e-9,rtol=1e-10)
        ratio=(score-old).exp()
        return -torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+(.06 if mode=='entropy' else 0.)*(lp.exp()*lp).sum(-1).mean()
    dif=float((batched.detach()-reference.detach()).abs().max())
    p,q=(torch.autograd.grad(objective(v),net.parameters(),retain_graph=True) for v in (batched,reference))
    gd=max(float((x-y).abs().max()) for x,y in zip(p,q))
    # Nonzero test even on batches with constant rewards. Differentiate all log probabilities.
    weights=torch.linspace(-1.,1.,batched.numel()).reshape_as(batched)
    p,q=(torch.autograd.grad((v*weights).mean(),net.parameters()) for v in (batched,reference))
    assert sum(float(w.norm()) for w in p)>1.e-6
    gd=max(gd,max(float((x-y).abs().max()) for x,y in zip(p,q)))
    assert max(dif,gd)<1.e-9
    torch.set_default_dtype(torch.float32)
    net.float()
    return dif,gd

def states():
    rows=[]
    for g,(_,n,e) in enumerate(DATA['dense']):
        ok=auditor(e,n).viable
        a=inputs(torch.tensor([e]),n)[0]
        for prefix in sorted(ok):
            j=len(prefix)
            if j>4:continue
            viable=[prefix+(v,) in ok for v in range(3)]
            legal=[all(prefix[i]!=v or a[j,i]!=1 for i in range(j)) for v in range(3)]
            if sum(legal)==sum(viable):continue
            assert all(not v or l for v,l in zip(viable,legal))
            rows.append((g,a,list(prefix)+[3]*(n-j),j,viable,legal))
    gs,a,x,j,v,l=zip(*rows)
    return torch.tensor(gs),torch.stack(a),torch.tensor(x),torch.tensor(j),torch.tensor(v),torch.tensor(l)
@torch.inference_mode()
def measure(net,batch):
    g,a,x,j,v,l=batch
    ix=torch.arange(len(j))
    def probs(t):
        return net(a,x,t,vertex=j).squeeze(1).softmax(-1)
    mean=probs(j/24)
    p0=probs(torch.zeros(len(j)))
    p1=probs(torch.ones(len(j)))
    out=[]
    for rep in range(12):
        t=schedule('random',len(j),23,21177+rep)[ix,j-1]
        p=probs(t)
        out.append(torch.stack([(p-mean).abs().sum(1)*.5,(p*v).sum(1),v[ix,p.argmax(1)].float()],1))
    agg=torch.stack(out).mean(0)
    return torch.cat([agg,(.5*(p0-p1).abs().sum(1))[:,None],((mean*v).sum(1))[:,None],(v.sum(1)/l.sum(1))[:,None]],1)

if __name__=='__main__':
    batch=states()
    with open('audit.csv','w') as f,open('critical.csv','w') as cf:
        w=csv.writer(f);c=csv.writer(cf)
        w.writerow('training mode seed logerror graderror tv_vs_mean mass_viable greedy_viable tv_extremes mean_viable legal_uniform'.split())
        c.writerow('training mode seed graph vertex tv_vs_mean mass_viable greedy_viable tv_extremes mean_viable legal_uniform'.split())
        for timing in ('bridge','mean'):
            for mode in ('ar','entropy'):
                for seed in SEEDS:
                    net=get(seed,timing+'_'+mode)
                    err=check_policy(net,mode,seed)
                    vals=measure(net,batch)
                    w.writerow([timing,mode,seed,*err,*vals.mean(0).tolist()])
                    for i,row in enumerate(vals.tolist()):
                        c.writerow([timing,mode,seed,int(batch[0][i]),int(batch[3][i])+1,*row])
                    print(timing,mode,seed,len(vals),err,flush=True)
