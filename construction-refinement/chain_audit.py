"""Independent check of graph-label sensitivity using both possible complete outputs.
Run with the root of the unpacked search-behavior evidence archive as argument.
"""
import csv,random,sys
from pathlib import Path
import torch
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from train import Net
from score import strip
torch.set_num_threads(1)

def solutions(n,layout):
    # Layout maps the physical position in the chain to the displayed vertex.
    path=torch.tensor(layout)
    b=path.shape[0]
    a=torch.zeros(b,n,n,dtype=torch.long)
    a.diagonal(dim1=1,dim2=2).fill_(2)
    for gap in (1,2):
        u,v=path[:,:-gap],path[:,gap:]
        idx=torch.arange(b)[:,None]
        a[idx,u,v]=1
        a[idx,v,u]=1
    targets=torch.zeros(2,b,n,dtype=torch.long)
    for j,direction in enumerate((1,-1)):
        targets[j].scatter_(1,path,(direction*torch.arange(n)%3).expand(b,n))
    assert (path[:,0]==0).all() and (targets[:,:,0]==0).all()
    assert (targets[0]!=targets[1]).any(1).all()
    return path,a,targets

@torch.inference_mode()
def run(arm,seed,n=40):
    b=48
    rng=random.Random(7712300+n)
    nat=[list(range(n)) for _ in range(b)]
    perm=[]
    for _ in range(b):perm.append([0]+rng.sample(list(range(1,n)),n-1))
    assert len(set(tuple(p) for p in perm))==b
    path,a,y=solutions(n,nat+perm)
    assert torch.equal(a[:b],a[b:].gather(1,path[b:,:,None].expand(-1,-1,n)).gather(2,path[b:,None,:].expand(-1,n,-1)))
    for z,(_,_,edges) in enumerate(strip(n)['shuffled']):
        assert len(edges)==2*n-3 and all(a[b+z,i,j]==1 for i,j in edges)
        assert (a[b+z]==1).sum()==2*len(edges)
    model=Net().eval()
    model.load_state_dict(torch.load(root/f'runs/{arm}-{seed}-2400.pt',map_location='cpu',weights_only=True)['actor'])
    with open(root/f'scores/{arm}-{seed}/scores.csv') as f:
        raw={(r['density'],int(r['rep'])):r['results'] for r in csv.DictReader(f) if r['suite']=='strip' and int(r['n'])==n}
    aa=torch.cat((a,a),0)
    yy=y.reshape(4*b,n)
    ar=torch.arange(4*b)
    out=[]
    for rep in range(4):
        key=890000000+1900000*seed+30000*n+rep*100
        t=torch.rand(b,n-1,generator=torch.Generator().manual_seed(key+300000000)).sort(-1).values
        g=torch.Generator().manual_seed(key)
        _=torch.randint(3,(b,n),generator=g)
        u=torch.rand(n-1,b,n-1,generator=g)
        log_y=torch.zeros(4*b,dtype=torch.float64)
        sampled=torch.full((2*b,n),3,dtype=torch.long)
        sampled[:,0]=0
        board=torch.full_like(yy,3);board[:,0]=0
        equiv_err=0.
        # Full output rows, independent of the optimized final-query sampling path.
        for j in range(1,n):
            t0=t[:,j-1]
            logits=model(aa,board,t0.repeat(4))[:,j]
            log_y+=logits.double().log_softmax(-1)[ar,yy[:,j]]
            # Move the requested variable with the relabeling and verify the readout.
            # The prefix must follow the same physical order for this control.
            rotated=torch.full((b,n),3,dtype=torch.long)
            rotated.scatter_(1,path[b:],board[:b])
            z=model(a[b:],rotated,t0)[torch.arange(b),path[b:,j]]
            diff=(z.softmax(-1)-logits[:b].softmax(-1)).abs().max().item()
            equiv_err=max(equiv_err,diff)
            assert diff<.0001
            board[:,j]=yy[:,j]
            p=model(a,sampled,t0.repeat(2))[:,j].log_softmax(-1).exp()
            sampled[:,j]=(p.cumsum(-1)[:,:2]<=u[j-1,:,j-1].repeat(2)[:,None]).sum(-1)
        assert torch.equal(board,yy)
        success=(sampled[None,:,:]==y).all(-1).any(0)
        probs=log_y.view(2,2*b).logsumexp(0).exp()
        assert (probs<=1+1e-7).all()
        for start,d in [(0,'natural'),(b,'shuffled')]:
            values=success[start:start+b].long().tolist()
            assert ''.join(map(str,values))==raw[d,rep],(arm,seed,rep,d)
            for i in range(b):
                out.append([arm,seed,d,rep,i,values[i],probs[start+i].item(),equiv_err])
    return out

if __name__=='__main__':
    with open('chain-audit.csv','x',newline='') as f:
        w=csv.writer(f);w.writerow('arm seed layout rep label_index sample_valid exact_probability max_equiv_error'.split())
        for a in ('fixed-grpo','fixed-ac'):
            for s in (11,23,47):
                data=run(a,s)
                w.writerows(data)
                f.flush()
                print(a,s,[sum(r[-2] for r in data if r[2]==d) for d in ['natural','shuffled']],max(r[-1] for r in data),flush=True)
