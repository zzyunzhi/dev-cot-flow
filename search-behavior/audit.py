"""Audit training stream equality, initialization, probability scoring and equivariance."""
import hashlib
from collections import defaultdict
from check_oracle import oracle_check,probe_check
from score import *
from mixed import stream
from summarize import read

def init_state(arm,s):
    return torch.load(f'runs/{arm}-{s}-0.pt',weights_only=True)
def backbone(arm,state):
    if mode(arm)=='flow':return {k.removeprefix('actor.'):v for k,v in state.items()}
    return state

@torch.inference_mode()
def audit(perms=True,partial=False):
    errors=[]
    for s in SEEDS:
        data=list(stream(s))
        hashes=[hashlib.sha256(e.numpy().tobytes()).hexdigest()[:20] for _,_,e,_ in data]
        common=backbone('group2',init_state('group2',s)['actor'])
        expected=init_state('critic2',s)['value']
        rng=torch.Generator().manual_seed(1911+s)
        n=24
        edges=torch.tensor([g[2] for g in json.loads(Path('fresh.json').read_text())['dense'][:12]])
        a=inputs(edges,n)
        perm=torch.cat([torch.tensor([0]),1+torch.randperm(n-1,generator=rng)])
        ap=a[:,perm][:,:,perm]
        t=torch.rand(12,generator=rng)
        full=torch.randint(3,(12,n),generator=rng)
        full[:,0]=0
        blanks=full.clone()
        blanks[:,2::3]=3
        for arm in ARMS:
            if partial and not Path(f'runs/{arm}-{s}-2400.pt').exists():continue
            init=init_state(arm,s)
            net=backbone(arm,init['actor'])
            for key,w in common.items():
                if key!='head.1.bias':assert torch.equal(w,net[key]),(s,arm,key)
            if mode(arm)=='order':assert (net['site.weight']==0).all()
            if mode(arm)=='flow':assert torch.equal(net['head.1.bias'],common['head.1.bias'])
            else:assert (net['head.1.bias']==0).all()
            if 'value' in init:
                assert all(torch.equal(v,init['value'][k]) for k,v in expected.items())
                fit=torch.load(f'runs/{arm}-{s}-2400.pt',weights_only=True)['value']
                assert fit['head.4.weight'].abs().sum()>0 and all(v.isfinite().all() for v in fit.values())
            rows=read(f'runs/{arm}-{s}.csv')
            assert [r['digest'] for r in rows]==hashes
            errors.append(max(float(r['rescore_error']) for r in rows))
            assert all(mathfinite(r) for r in rows)
            m=load(arm,s)
            if not perms:continue
            if mode(arm)=='order':
                q,z=m(a,blanks,t,blanks==3)
                qp,zp=m(ap,blanks[:,perm],t,blanks[:,perm]==3)
                torch.testing.assert_close(q[:,perm].exp(),qp.exp(),rtol=1e-4,atol=2e-5)
                torch.testing.assert_close(z[:,perm].softmax(-1),zp.softmax(-1),rtol=1e-4,atol=2e-5)
            elif mode(arm)=='flow':
                p=m(a,full,t).exp()
                pp=m(ap,full[:,perm],t).exp()
                torch.testing.assert_close(p[:,perm[1:]-1],pp,rtol=1e-4,atol=2e-5)
            else:
                for v in [2,11,20]:
                    y=m(a,blanks,t,vertex=v)[:,0].softmax(-1)
                    torch.testing.assert_close(y,m(a,blanks,t)[:,v].softmax(-1),rtol=1e-4,atol=2e-5)
            print('Verified',arm,s)
    print(len(errors),'fits checked. Largest joint log-probability discrepancy',max(errors))
def mathfinite(r):
    import math
    return all(math.isfinite(float(v)) for k,v in r.items() if v and k!='digest')
if __name__=='__main__':
    oracle_check()
    probe_check()
    audit(partial='--partial' in sys.argv)
