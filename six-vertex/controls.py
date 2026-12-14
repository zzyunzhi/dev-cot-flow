"""Probes with the same local inputs and different futures, plus distractor vertices."""
from diagnostics import *
from train import *
@torch.inference_mode()
def probes():
    e=torch.tensor([x[2] for x in data()['paths']])
    x=torch.tensor([[0,2,3,3,3,3]]*len(e))
    rows=[]
    for mode,seed in itertools.product(('ar','entropy'),SEEDS):
        net=get(seed,mode)
        p=net(inputs(e,6),x,torch.tensor([.2]))[:,2].softmax(-1)
        for i,(length,*_) in enumerate(data()['paths']):
            c=2 if length==2 else 1
            rows.append([seed,mode,i,length,c,int(p[i].argmax()),*p[i].tolist()])
    save('path.csv','seed mode index path_length correct argmax red green blue',rows)
@torch.inference_mode()
def distract():
    rows=[]
    _,n,e=dataset('six')
    for mode,seed in itertools.product(MODES,SEEDS):
        net=get(seed,mode)
        gen=torch.Generator().manual_seed(115543+seed)
        for i in range(0,len(e),8):
            part=e[i:i+8].repeat_interleave(8,0);b=len(part)
            x=torch.randint(3,(b,24),generator=gen) if mode=='flow' else torch.full((b,24),3)
            x[:,0]=0
            noise=torch.rand(5,b,23,generator=gen)
            for test,es,m in [('alone',part,6),('isolates',part,24),('disjoint',torch.cat([torch.roll(part,j*8,0)+6*j for j in range(4)],1),24)]:
                a=inputs(es,m);s=x[:,:m].clone()
                for j in range(5):
                    z=net(a,s,torch.tensor([j/5]))
                    if mode=='flow':s[:,1:]=draw(jump_logp(z[:,1:],s[:,1:],.2),noise[j,:,:m-1])
                    else:s[:,j+1]=draw(z[:,j+1].log_softmax(-1),noise[j,:,0])
                good=check(s,part).reshape(-1,8)
                for j,v in enumerate(good):rows.append([seed,mode,i+j,test,8,int(v.sum())])
    save('distract.csv','seed mode index case draws wins',rows)


@torch.inference_mode()
def ring():
    # A fixed red hub, a blue start and an eight-cycle. Put the next AR index
    # at distance 3 or 4 from blue by swapping labels, preserving the prefix.
    edges=[(0,i) for i in range(1,9)]+[(i,1+i%8) for i in range(1,9)]
    def swap(x,i):return 2 if x==i else i if x==2 else x
    e=torch.tensor([[[swap(u,i),swap(v,i)] for u,v in edges] for i in [4,5]])
    q=torch.tensor([[0,2]+[3]*7]*2)
    rows=[]
    for seed,mode in itertools.product(SEEDS,('ar','entropy')):
        net=get(seed,mode)
        z=net(inputs(e,9),q,torch.tensor([1/8]))[:,2]
        p=z.softmax(-1)
        err=(p[0]-p[1]).abs().max().item()
        assert err<1e-4
        for i in range(2):
            rows.append([seed,mode,3+i,1+i,int(p[i].argmax()),*p[i].tolist(),err])
    save('ring.csv','seed mode distance correct argmax red green blue max_difference',rows)
if __name__=='__main__':probes();distract();ring()
