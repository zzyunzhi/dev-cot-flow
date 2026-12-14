"""Offline intervention on frozen policies. Each paired column keeps one color policy
and its sampling stream. Each site network supplies its own full conditional distribution."""
from evaluate import model,select
from compare import panel,times
from train import draw,check,SEEDS
import torch,csv

@torch.inference_mode()
def replay():
    nets={s:model('order',s,2400) for s in SEEDS}
    with open('site-crossover.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('site color graph wins pass4'.split())
        for s in SEEDS:
            for lo in range(0,96,8):
                e,a,key=panel('dense',lo,s)
                b=len(e);idx=torch.arange(b)
                _,t=times(b,23,key,'bridge')
                g=torch.Generator().manual_seed(key)
                torch.randint(3,(b,24),generator=g)
                u=torch.rand(23,b,23,generator=g)
                v=torch.rand(23,b,generator=torch.Generator().manual_seed(key+500000000))
                for source in SEEDS:
                    x=torch.full((b,24),3);x[:,0]=0
                    for j in range(23):
                        site,z=nets[source](a,x,t[:,j],x==3)
                        if source!=s:
                            _,z=nets[s](a,x,t[:,j],x==3)
                        ids=select(site,v[j])
                        assert (x[idx,ids]==3).all()
                        x[idx,ids]=draw(z[idx,ids].log_softmax(-1),u[j,idx,ids-1])
                    assert (x<3).all() and (x[:,0]==0).all()
                    for i,ok in enumerate(check(x,e).view(8,16)):
                        w.writerow([source,s,lo+i,int(ok.sum()),int(ok.view(-1,4).any(1).sum())])
            print('finished color',s,flush=True);f.flush()
if __name__=='__main__':replay()
