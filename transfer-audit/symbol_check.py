"""Hold timestamps and random numbers fixed. Change the input graph only for the first pass."""
from evaluate import model
from train import inputs,check,draw
from compare import panel,times
from summarize import write,read
import torch,json
from pathlib import Path

@torch.inference_mode()
def audit(s,n):
    net=model('scratch',s,2400)
    rows=[]
    for lo in range(0,96,8):
        if n==24:e,a,key=panel('dense',lo,s)
        else:
            cases=json.loads(Path('graphs.json').read_text())['six']
            e=torch.tensor([z[2] for z in cases[lo:lo+8]]).repeat_interleave(16,0)
            a=inputs(e,n)
            key=259000+s*3010+lo*31
        b=len(e);k=n-1
        _,t=times(b,2*k,key,'bridge')
        g=torch.Generator().manual_seed(key)
        torch.randint(3,(b,n),generator=g)
        u=torch.rand(2*k,b,k,generator=g)
        x0=torch.full((b,n),3);x0[:,0]=0
        def draft(adj):
            d=torch.full_like(x0,3)
            for j in range(k):
                z=net(adj,x0,t[:,j],d,torch.zeros(b,dtype=torch.long),j+1)[:,0]
                d[:,j+1]=draw(z.log_softmax(-1),u[j,:,j])
            return d
        own=draft(a)
        other=draft(a.roll(16,dims=0))
        for mode,seen in [('original',own),('other_graph_same_draws',other)]:
            x=x0.clone()
            for j in range(k):
                z=net(a,x,t[:,k+j],seen,torch.ones(b,dtype=torch.long),j+1)[:,0]
                x[:,j+1]=draw(z.log_softmax(-1),u[k+j,:,j])
            ok=check(x,e)
            for i,y in enumerate(ok.view(8,16)):
                v=seen.view(8,16,n)[i,:,1:]
                diff=v!=own.view(8,16,n)[i,:,1:]
                rows.append(dict(n=n,seed=s,mode=mode,graph=lo+i,trials=16,wins=int(y.sum()),
                                 total=v.numel(),changed=int(diff.sum()),boards_changed=int(diff.any(1).sum()),
                                 symbol0=int((v==0).sum()),symbol1=int((v==1).sum()),symbol2=int((v==2).sum())))
    write(f'runs/symbols-{s}-{n}.csv',rows)

if __name__=='__main__':
    for s in (11,23,47):
        for n in (6,24):
            audit(s,n)
            print(s,n)
