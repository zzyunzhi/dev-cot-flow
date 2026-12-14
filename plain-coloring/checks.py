"""Independent checks of the sampler, graph splits and GRPO log probabilities."""
import torch,math,csv,itertools,hashlib
from pathlib import Path
from panels import panels,colorable
from measure import *
def graph_checks():
    train12=set()
    for seed in SEEDS:
        for j,n,e,key in mixed.stream(seed):
            if n==12:train12.update(tuple(map(tuple,row)) for row in e.tolist())
    seen=set()
    for split,nlist in [('val',VAL),('test',TEST),('new',(24,40))]:
        for n in nlist:
            for density,graphs in panels(n,split).items():
                e=torch.tensor([g[2] for g in graphs]);a=inputs(e,n)
                for j,(_,nn,edges) in enumerate(graphs):
                    key=(n,tuple(map(tuple,edges)))
                    assert key not in seen and nn==n and (n!=12 or key[1] not in train12)
                    seen.add(key)
                    assert len(edges)==((4*n+1)//3 if density=='sparse' else (55*n+12)//24)
                    assert torch.equal(a[j],a[j].T) and (a[j]==1).sum()==2*len(edges)
                    assert (a[j].diagonal()==2).all() and set(a[j].flatten().tolist())<={0,1,2}
                    assert colorable(n,edges)
    print('test and validation graphs verified',len(seen),flush=True)
def checks():
    torch.set_num_threads(1)
    for arch in ARCH:
        n=9
        edges=torch.tensor([[[0,1],[1,2],[2,3],[3,4],[1,4],[0,2],[5,6]]]*8)
        a=inputs(edges,n);b=8
        torch.manual_seed(173)
        m=train.Block().double()
        with torch.no_grad():
            m.bias.normal_()
        h=torch.randn((b,n,32),dtype=torch.double,requires_grad=True)
        actual=m(h,a)
        q,k,v=m.qkv(m.ln(h)).reshape(b,n,3,4,8).permute(2,0,3,1,4).unbind(0)
        score=(q@k.transpose(-1,-2))/math.sqrt(8)+m.bias[a.remainder(3)].permute(0,3,1,2)
        ref=h+m.o((score.softmax(-1)@v).transpose(1,2).reshape_as(h));ref=ref+m.ff(ref)
        torch.testing.assert_close(actual,ref,atol=1.e-10,rtol=1.e-10)
        args=[h,*m.parameters()]
        for first,second in zip(torch.autograd.grad(actual.square().sum(),args),torch.autograd.grad(ref.square().sum(),args)):
            torch.testing.assert_close(first,second,atol=1.e-10,rtol=1.e-10)
        ix=torch.arange(8)%9
        torch.testing.assert_close(m(h,a,ix)[:,0],actual[torch.arange(8),ix],atol=1.e-10,rtol=1.e-10)
        for mode in MODES:
            net=create(mode,11)
            torch.manual_seed(2341)
            with torch.no_grad():
                head=(net.actor if mode=='flow' else net).head[-1]
                head.weight.normal_(0,.06)
                if mode=='order':net.site.weight.normal_(0,.06)
            key=74916
            if mode=='flow':
                (x,y,old),ts,r=mixed.flow_rollout(net,mode,a,edges,key)
            elif mode=='fixed':
                (x,y,old),ts,r=mixed.fixed_rollout(net,'ar',a,edges,key)
            else:
                (x,allowed,vs,y,old),ts,r,_=mixed.choose_rollout(net,'order',a,edges,key)
                assert torch.equal(allowed,x==3)
            assert (x[:,:,0]==0).all()
            full=x[:,-1].clone()
            idx=torch.arange(len(x))
            if mode=='flow':full[:,1:]=y[:,-1]
            elif mode=='fixed':full[:,-1]=y[:,-1,0]
            else:full[idx,vs[:,-1]]=y[:,-1]
            assert torch.equal(r.flatten().bool(),~((full[:,:,None]==full[:,None,:]) & (a.repeat_interleave(8,0)==1)).any(1).any(1))
            rows=x.flatten(0,1);adj=a.repeat_interleave(8*(n-1),0)
            ib=torch.arange(len(rows))
            if mode=='order':
                ls,z=net(adj,rows,ts.flatten(),rows==3)
                score=ls[ib,vs.flatten()]+z[ib,vs.flatten()].log_softmax(-1)[ib,y.flatten()]
            elif mode=='fixed':
                z=net(adj,rows,ts.flatten())[ib,1+ib%(n-1)]
                score=z.log_softmax(-1)[ib,y.flatten()]
            else:
                lp=net(adj,rows,ts.flatten());score=lp.gather(-1,y.flatten(0,1).unsqueeze(2)).squeeze(-1).sum(-1)
            torch.testing.assert_close(score.view_as(old),old,atol=.0001,rtol=1.e-5)
        print(arch,'layers, gradients, fixed query, actions, terminal scores passed',flush=True)
if __name__=='__main__':
    checks();graph_checks()
