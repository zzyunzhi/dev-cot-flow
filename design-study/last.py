"""Independent final-round intervention. Same first 22 rounds, same random numbers."""
from compare import panel
from bridge import schedule
from train import draw,jump_logp,get,check
import csv,sys,torch
@torch.inference_mode()
def run(seed):
    net=get(seed,'bridge_flow')
    with open(f'runs/last-{seed}.csv','w') as out:
        w=csv.writer(out);w.writerow('seed graph width calls trials wins pass4 conflicts'.split())
        for lo in range(0,96,8):
            e,a,key=panel('dense',lo,seed)
            b=len(e)
            g=torch.Generator().manual_seed(key)
            initial=torch.randint(3,(b,24),generator=g);initial[:,0]=0
            u=torch.rand(23,b,23,generator=g)
            t=schedule('random',b,23,key)
            order=torch.rand(23,b,23,generator=torch.Generator().manual_seed(key+4094911)).argsort(2)[22]
            def proposal(x,j):
                z=net(a,x,t[:,j])[:,1:]
                return draw(jump_logp(z,x[:,1:],.2),u[j])
            pre=initial.clone()
            for j in range(22):pre[:,1:]=proposal(pre,j)
            target=proposal(pre,22)
            for width in (23,6,1):
                x=pre.clone();frozen=pre.clone();calls=22
                for ids in order.split(width,dim=1):
                    calls+=1
                    y=proposal(x,22)
                    frozen.scatter_(1,ids+1,target.gather(1,ids))
                    x.scatter_(1,ids+1,y.gather(1,ids))
                assert torch.equal(frozen[:,1:],target) and torch.all(x[:,0]==0)
                bad=(x.gather(1,e[:,:,0])==x.gather(1,e[:,:,1])).sum(1)
                assert torch.equal(check(x,e),bad==0)
                for q,z in enumerate(bad.view(8,16)):
                    ok=z==0
                    w.writerow([seed,lo+q,width,calls,16,int(ok.sum()),int(ok.view(4,4).any(1).sum()),int(z.sum())])
if __name__=='__main__':run(int(sys.argv[1]))
