"""Same 529 color proposals per trial. Refresh the board in batches of 23, 6 or 1 sites."""
from measure import panel
from bridge import schedule
from train import draw,jump_logp,get,check
import csv,sys,torch
@torch.inference_mode()
def run(seed):
    net=get(seed,'bridge_flow')
    with open(f'runs/sweep-{seed}.csv','w') as out:
        w=csv.writer(out);w.writerow('seed graph width calls trials wins pass4'.split())
        for lo in range(0,96,8):
            e,a,key=panel('dense',lo,seed)
            b=len(e);ix=torch.arange(b)[:,None]
            g=torch.Generator().manual_seed(key)
            start=torch.randint(3,(b,24),generator=g);start[:,0]=0
            u=torch.rand(23,b,23,generator=g)
            t=schedule('random',b,23,key)
            order=torch.rand(23,b,23,generator=torch.Generator().manual_seed(key+4094911)).argsort(2)+1
            for width in (23,6,1):
                x=start.clone();calls=0
                for j in range(23):
                    for ids in order[j].split(width,dim=1):
                        calls+=1
                        if width==1:z=net(a,x,t[:,j],vertex=ids[:,0])
                        else:z=net(a,x,t[:,j])[ix,ids]
                        lp=jump_logp(z,x[ix,ids],.2)
                        x[ix,ids]=draw(lp,u[j][ix,ids-1])
                assert (x[:,0]==0).all()
                for q,oks in enumerate(check(x,e).view(8,16)):
                    w.writerow([seed,lo+q,width,calls,16,int(oks.sum()),int(oks.view(4,4).any(1).sum())])
                out.flush()
            print(seed,lo,flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
