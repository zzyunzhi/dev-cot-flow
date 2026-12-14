"""Numerical tests of the starting transition, graph visibility, and advantage recursion."""
import csv, hashlib
import torch
from credit import SEEDS, ARMS, actor, gae
from train import inputs, Net
from initialization import initial_stay
from mixed import stream, flow_rollout
from flow_readout import ParallelFlow

def hidden(net, a, x, t, clue):
    h=net.color(x)+net.clue(clue)+net.clock(t.reshape(-1,1,1))
    for block in net.layers:
        h=block(h,a)
    return net.head[0](h)

def gradient(net,a,x,t):
    with torch.enable_grad():
        y=net(a,x,t).exp()
        assert torch.equal(y[0],y[1])
        diff=torch.autograd.grad(y[0,0,1]-y[1,0,1],net.actor.head[-1].weight)[0]
        return diff.abs().max().item()

@torch.no_grad()
def check():
    for K in (2,3,7):
        p=initial_stay(K,2)
        m=torch.full((K,K),(1-p)/(K-1),dtype=torch.double)
        m.fill_diagonal_(p)
        u=torch.full_like(m,1/K)
        torch.testing.assert_close(m@m-u,(torch.eye(K,dtype=m.dtype)-u)/2,rtol=1e-12,atol=1e-12)
    v=torch.tensor([[.1,.2,.35],[.7,.5,.3]])
    y=torch.tensor([1.,0.])
    torch.testing.assert_close(gae(v,y,1.),y[:,None]-v)
    delta=torch.cat((v[:,1:],y[:,None]),1)-v
    torch.testing.assert_close(gae(v,y,0.),delta)
    a=inputs(torch.tensor([[[0,1],[2,3]],[[0,2],[1,3]]]),4)
    x=torch.tensor([[0,1,2,1]]).expand(2,4)
    t=torch.tensor([.1,.1])
    clue=torch.tensor([[1,0,0,0]]).expand(2,4)
    perm=torch.tensor([3,2,0,1])
    for seed in SEEDS:
        torch.manual_seed(seed)
        old=Net()
        g0=gradient(ParallelFlow.uniform(old),a,x,t)
        g1=gradient(actor(seed,0),a,x,t)
        assert g0<1e-7 and g1>1e-4
        print(seed,'max change in the derivative of a color probability with respect to the output weights',round(g0,6),round(g1,6))
        z0=hidden(old,a,x,t,clue)
        torch.testing.assert_close(z0[0],z0[1],rtol=0,atol=0)
        model=actor(seed,2)
        z=hidden(model.actor,a,x,t,clue)
        distance=(z[0]-z[1]).abs().max().item()
        assert distance>1e-4
        print(seed,'largest change in a hidden feature for the same colors and two graphs',round(distance,6))
        torch.testing.assert_close(z[:,perm],hidden(model.actor,a[:,perm][:,:,perm],x[:,perm],t,clue[:,perm]))
        initial=model.state_dict()
        graphs=list(stream(seed))
        digests=[hashlib.sha256(e.numpy().tobytes()).hexdigest()[:20] for _,n,e,key in graphs]
        j,n,e,key=graphs[0]
        for arm in ARMS:
            net=actor(seed,int(arm[-1]))
            with open(f'runs/{arm}-{seed}.csv',newline='') as log:
                rows=list(csv.DictReader(log))
            assert digests==[r['digest'] for r in rows]
            (boards,actions,_),times,rewards=flow_rollout(net,'flow',inputs(e,n),e,key)
            assert int(rewards.sum())==int(rows[0]['wins'])
            assert torch.equal(boards[:,1:,1:],actions[:,:-1])
            assert (boards[:,:,0]==0).all() and (times[:,1:]>=times[:,:-1]).all()
            p=initial_stay(3,int(arm[-1]))
            expected=torch.full((2,3,3),(1-p)/2).scatter_(2,x[:,1:,None],p)
            torch.testing.assert_close(net(a,x,t).exp(),expected,rtol=1e-6,atol=1e-7)
            saved=torch.load(f'runs/{arm}-{seed}-0.pt',weights_only=True)['actor']
            for name,weight in net.state_dict().items():
                assert torch.equal(saved[name],weight)
                if name!='actor.head.1.bias':assert torch.equal(initial[name],weight)
            fitted=torch.load(f'runs/{arm}-{seed}-2400.pt',weights_only=True)
            if arm.startswith('critic'):
                values=fitted['value']
                assert all(v.isfinite().all() for v in values.values())
                assert values['head.4.weight'].abs().sum()>0
                assert any(not torch.equal(saved[key],w) for key,w in fitted['actor'].items())
    print('Transition, graph visibility, equivariance, graph streams, paired initialization, first rollouts, learned parameters and GAE checks passed.')
if __name__=='__main__':check()
