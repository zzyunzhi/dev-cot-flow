"""Retrospective checks, with no information given to the actor."""
from pathlib import Path
import torch, json, sys
from train import inputs, draw, jump_logp, check, Net
from compare import times
from summarize import read, write

def reference(seed,n,clock):
    if n==24:
        return [r for r in read(f'old/test-{clock}-flow-{seed}.csv') if r['tag']=='dense' and r['test']==clock]
    return [r for r in read(f'old/eval-flow-{seed}-2400-{clock}-40.csv') if r['panel']=='dense']

@torch.inference_mode()
def replay(seed,n,clock):
    net=Net()
    net.load_state_dict(torch.load(f'runs/{clock}_flow-{seed}-2400.pt',map_location='cpu',weights_only=True))
    net.eval()
    graphs=json.loads(Path('fresh.json' if n==24 else 'forty.json').read_text())['dense']
    ref=reference(seed,n,clock)
    assert len(ref)==len(graphs)
    k=n-1
    records=[]
    for start in range(0,len(graphs),8):
        e=torch.tensor([r[2] for r in graphs[start:start+8]]).repeat_interleave(16,0)
        a=inputs(e,n)
        key=632000+seed*3010+start*31+len(e[0])*1000000
        b=len(e)
        _,t=times(b,k,key,clock)
        rng=torch.Generator().manual_seed(key)
        x=torch.randint(3,(b,n),generator=rng);x[:,0]=0
        u=torch.rand(k,b,k,generator=rng)
        bad=[]
        for j in range(k):
            z=net(a,x,t[:,j])[:,1:]
            x[:,1:]=draw(jump_logp(z,x[:,1:],.2),u[j])
            l,r=e.unbind(-1)
            bad.append((x.gather(1,l)==x.gather(1,r)).sum(-1))
        assert (x[:,0]==0).all()
        trace=torch.stack(bad,1)
        assert torch.equal(trace[:,-1]==0,check(x,e))
        for i,tr in enumerate(trace.view(8,16,k)):
            ok=(tr[:,-1]==0)
            ever=(tr==0).any(1)
            before=(tr[:,:-1]==0).any(1)
            def group(y):return int(y.view(4,4).any(1).sum())
            original=ref[start+i]
            assert (int(original['graph']),int(original['wins']),int(original['pass4']))==(start+i,int(ok.sum()),group(ok))
            records.append(dict(n=n,clock=clock,seed=seed,graph=start+i,trials=16,
                final=int(ok.sum()),ever=int(ever.sum()),lost=int((before&~ok).sum()),first_last=int((~before&ok).sum()),
                final4=group(ok),ever4=group(ever),one_edge=int((tr[:,-1]==1).sum()),
                min_edges=int(tr.min(1).values.sum()),final_edges=int(tr[:,-1].sum())))
    write(f'trace-{clock}-{n}-{seed}.csv',records)
    print(n,clock,seed,sum(r['final4'] for r in records),sum(r['ever4'] for r in records),flush=True)
if __name__=='__main__':
    for n in (24,40):
        for clock in ('bridge','mean'):
            replay(int(sys.argv[1]),n,clock)
