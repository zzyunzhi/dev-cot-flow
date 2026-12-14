"""Replay the policies on 96 additional dense graphs. No training or checkpoint selection."""
import csv,torch,random,json,itertools,sys
from pathlib import Path
from fresh import colorable
from measure import DATA
from train import data,inputs,get,draw,check,jump_logp
from actors import load
from bridge import schedule

def new_graphs():
    rng=random.Random(809143112)
    forbidden={tuple(map(tuple,es)) for bank in (data(),DATA) for cases in bank.values() for _,n,es in cases if n==24}
    pairs=list(itertools.combinations(range(24),2))
    out=[]
    while len(out)<96:
        edges=tuple(sorted(rng.sample(pairs,55)))
        if edges in forbidden or not colorable(24,edges):continue
        forbidden.add(edges);out.append(edges)
    Path('additional.json').write_text(json.dumps(out,separators=(',',':')))

@torch.inference_mode()
def replay(s):
    graphs=json.loads(Path('additional.json').read_text())
    ordered=load(s,'order')
    nets={'fixed':get(s,'bridge_entropy'),'flow':get(s,'bridge_flow'),'order':ordered}
    with open(f'runs/additional-{s}.csv','w') as f:
        w=csv.writer(f);w.writerow('seed graph policy trials wins pass4'.split())
        for lo in range(0,96,8):
            e=torch.tensor(graphs[lo:lo+8]).repeat_interleave(16,0)
            a=inputs(e,24);b=len(e);batch=torch.arange(b)
            key=111329176+lo*931+s*8501
            g=torch.Generator().manual_seed(key)
            ts=schedule('random',b,23,key)
            start=torch.randint(3,(b,24),generator=g);start[:,0]=0
            u=torch.rand(23,b,23,generator=g)
            r=torch.rand(23,b,generator=torch.Generator().manual_seed(500000000+key))
            for rule in ('order','fixed','flow','fixed_saturation','order_saturation'):
                x=start.clone()
                if rule!='flow':x[:,1:]=3
                for j in range(23):
                    if rule=='flow':
                        z=nets['flow'](a,x,ts[:,j])[:,1:]
                        x[:,1:]=draw(jump_logp(z,x[:,1:],.2),u[j])
                        continue
                    if rule.startswith('order'):
                        l,z=ordered(a,x,ts[:,j],x==3)
                    if rule.endswith('saturation'):
                        cols=(x[:,:,None]==torch.arange(3)).float()
                        sat=(((a==1).float()@cols)>0).sum(2)
                        sat=sat.masked_fill(x!=3,-1)
                        best=sat==sat.max(1,keepdim=True).values
                        l=torch.zeros_like(sat,dtype=torch.float).masked_fill(~best,-torch.inf).log_softmax(-1)
                    if rule=='fixed':i=torch.full((b,),j+1)
                    else:
                        cum=l.double().exp().cumsum(1)
                        i=(cum<=r[j,:,None]*cum[:,-1:]).sum(1)
                    assert (x[batch,i]==3).all()
                    logits=z[batch,i] if rule.startswith('order') else nets['fixed'](a,x,ts[:,j],vertex=i)[:,0]
                    x[batch,i]=draw(logits.log_softmax(-1),u[j,batch,i-1])
                assert (x<3).all() and (x[:,0]==0).all()
                for q,z in enumerate(check(x,e).view(8,16)):
                    w.writerow([s,lo+q,rule,16,int(z.sum()),int(z.view(4,4).any(1).sum())])
            f.flush()
        print(s,'additional complete',flush=True)

if __name__=='__main__':
    if len(sys.argv)==1:new_graphs()
    else:replay(int(sys.argv[1]))
