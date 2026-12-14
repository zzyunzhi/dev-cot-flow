"""Hand-coded baseline on the additional dense panel. No network calls."""
import csv,torch,json
from train import SEEDS,inputs,draw,check
from pathlib import Path
graphs=json.loads(Path("additional.json").read_text())
with open('runs/greedy.csv','w') as f:
    w=csv.writer(f);w.writerow('seed graph policy trials wins pass4'.split())
    for s in SEEDS:
        for lo in range(0,96,8):
            e=torch.tensor(graphs[lo:lo+8]).repeat_interleave(16,0)
            a=inputs(e,24);b=len(e);batch=torch.arange(b)
            key=111329176+lo*931+s*8501
            g=torch.Generator().manual_seed(key)
            torch.randint(3,(b,24),generator=g)
            u=torch.rand(23,b,23,generator=g)
            r=torch.rand(23,b,generator=torch.Generator().manual_seed(500000000+key))
            for kind in ('legal_fixed','legal_saturation'):
                x=torch.full((b,24),3);x[:,0]=0
                for j in range(23):
                    used=((a==1).float()@(x[:,:,None]==torch.arange(3)).float())>0
                    if kind=='legal_fixed':site=torch.full((b,),j+1)
                    else:
                        sat=used.sum(2).masked_fill(x!=3,-1)
                        cum=(sat==sat.max(1,keepdim=True).values).double().cumsum(1)
                        site=(cum<=cum[:,-1:]*r[j,:,None]).sum(1)
                    assert (x[batch,site]==3).all()
                    ok=~used[batch,site];ok[~ok.any(1)]=True
                    probs=ok.float()/ok.sum(1,keepdim=True)
                    x[batch,site]=draw(probs.log(),u[j,batch,site-1])
                for q,z in enumerate(check(x,e).view(8,16)):
                    w.writerow([s,lo+q,kind,16,int(z.sum()),int(z.view(4,4).any(1).sum())])
