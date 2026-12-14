"""Audit scratchpad state, reward, and teacher-forced scores. Hold draws fixed while intervening on the tape."""
import json,sys,torch
from train import inputs,bank,draw,check
from scratch import collect
from evaluate import model
from compare import panel,times
from summarize import read,write

def check_training(net,s):
    e=bank()[torch.arange(8)*7+s]
    a=inputs(e,6)
    (states,drafts,actions,scores),times_,ok=collect(net,a,e,880001+s)
    ar=torch.arange(64)
    d=torch.full((64,6),3);x=d.clone();x[:,0]=0
    adj=a.repeat_interleave(8,0)
    for j in range(10):
        assert torch.equal(states[:,j],x) and torch.equal(drafts[:,j],d)
        phase=torch.full((64,),int(j>=5))
        i=j%5+1
        with torch.no_grad():
            lp=net(adj,x,times_[:,j],d,phase,None)[:,i].log_softmax(1)
            torch.testing.assert_close(lp[ar,actions[:,j]],scores[:,j],atol=2e-4,rtol=5e-5)
        if j<5:d[:,i]=actions[:,j]
        else:x[:,i]=actions[:,j]
    valid=~((x[:,:,None]==x[:,None,:])&(adj==1)).any((1,2))
    assert torch.equal(ok.view(-1).bool(),valid)
    j=torch.arange(10).repeat(64)
    z=net(a.repeat_interleave(80,0),states.flatten(0,1),times_.flatten(),drafts.flatten(0,1),j//5,j%5+1)[:,0]
    score=z.log_softmax(1).gather(1,actions.reshape(-1,1)).view(64,10)
    maxerr=float((score.detach()-scores).abs().max())
    assert maxerr<.001
    # Training reward can saturate. Check the direct dependence of each phase's score on its parameters.
    grads=[torch.autograd.grad(score[:,sl].mean(),net.head[1].weight,retain_graph=True)[0].norm().item() for sl in [slice(5),slice(5,10)]]
    assert all(x>0 for x in grads)
    print('training replay',s,maxerr,grads)

@torch.inference_mode()
def audit(s,net):
    old=read(f'original/eval-scratch-{s}-2400-bridge-24.csv')
    rows=[]
    for lo in range(0,96,8):
        e,a,key=panel('dense',lo,s)
        b=len(e);k=23
        _,t=times(b,46,key,'bridge')
        g=torch.Generator().manual_seed(key)
        torch.randint(3,(b,24),generator=g)
        u=torch.rand(46,b,23,generator=g)
        d=torch.full((b,24),3);x0=d.clone();x0[:,0]=0
        for j in range(k):
            z=net(a,x0,t[:,j],d,torch.zeros(b,dtype=torch.long),j+1)[:,0]
            d[:,j+1]=draw(z.log_softmax(-1),u[j,:,j])
        assert (d[:,1:]<3).all()
        shuffled=d.clone()
        shuffled[:,1:]=d[:,1:].gather(1,torch.rand(b,k,generator=g).argsort(1))
        for mode,seen in [('own',d),('different_graph',d.roll(16,dims=0)),('permuted_vertices',shuffled)]:
            x=x0.clone()
            for j in range(k):
                z=net(a,x,t[:,k+j],seen,torch.ones(b,dtype=torch.long),j+1)[:,0]
                x[:,j+1]=draw(z.log_softmax(-1),u[k+j,:,j])
            assert (x<3).all() and (x[:,0]==0).all()
            ok=check(x,e)
            for i,y in enumerate(ok.view(8,16)):
                r=dict(seed=s,mode=mode,graph=lo+i,trials=16,wins=int(y.sum()),pass2=int(y.view(8,2).any(1).sum()),pass4=int(y.view(4,4).any(1).sum()))
                if mode=='own':
                    ref=next(row for row in old if row['panel']=='dense' and int(row['graph'])==lo+i)
                    assert all(r[k]==int(ref[k]) for k in ['wins','pass2','pass4'])
                rows.append(r)
    write(f'runs/draft-{s}.csv',rows)
    print('replay',s)
if __name__=='__main__':
    for s in [11,23,47]:
        net=model('scratch',s,2400)
        check_training(net,s)
        audit(s,net)
