"""Independent final-checkpoint replay. Does not import the training or evaluation code.
Read only inputs and actor parameters during inference. Compare output files afterwards.
"""
import csv,json,tarfile,re,math,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from collections import defaultdict,Counter
import torch
from torch.nn import functional as f
torch.set_num_threads(1)
SEEDS=(11,23,47)
def rng(s):return torch.Generator().manual_seed(s)
@lru_cache(None)
def formulas(n,m):
    out={}
    with tarfile.open(f'uf{n}-{m}.tar.gz') as z:
        for part in z.getmembers():
            if not part.name.endswith('.cnf'):continue
            j=int(part.name.split('-')[-1].split('.')[0])-1
            text=z.extractfile(part).read().decode().partition('%')[0]
            cls=[[int(t) for t in line.split()] for line in text.splitlines() if re.match(r'^\s*-?\d',line)]
            assert len(cls)==m and all(len(l)==4 and l[-1]==0 for l in cls)
            out[j]=[c[:3] for c in cls]
    assert set(out)==set(range(1000))
    return [out[k] for k in range(1000)]
def house(j):
    return (j//9,j%9,3*(j//27)+j%9//3)
def linked(i,j):return i!=j and any(a==b for a,b in zip(house(i),house(j)))
neighbor=[[j for j in range(81) if linked(i,j)] for i in range(81)]
def valid(task,instance,v):
    if task=='sat':
        return all(any((l>0)==bool(v[abs(l)-1]) for l in c) for c in instance)
    if task=='sum':
        return sum(x for x,t in zip(instance[2:],v) if t)==instance[1]
    it=iter(v)
    out=[next(it) if k==-1 else k for k in instance]
    return all(out[i]!=out[j] for i in range(81) for j in neighbor[i])
def tensors(task,ex,n):
    b=len(ex)
    if task=='sat':
        c=torch.tensor(ex)
        ix=c.abs()-1
        neg=(c<0).long()
        adj=torch.zeros((b,n,n),dtype=torch.long)
        for d in [-1,1]:
            adj[torch.arange(b)[:,None,None],ix,ix.roll(d,2)]=2
        def encode(board):
            vals=board[torch.arange(b)[:,None,None],ix]+3*neg
            a=vals[:,:,[1,2,0]]
            z=vals[:,:,[2,0,1]]
            hi=a.maximum(z)
            off=hi*(hi+1)//2+a.minimum(z)
            ids=((torch.arange(b)[:,None,None]*n+ix)*2+neg)*21+off
            return torch.bincount(ids.flatten(),minlength=b*n*42).reshape(b,n,42).float()
    if task=='sum':
        adj=torch.zeros((b,n,n),dtype=torch.long)
        inputs=torch.tensor([[[w/m,t/(m*n),1/n] for w in weights] for m,t,*weights in ex],dtype=torch.float32)
        def encode(board):return inputs
    if task=='sudoku':
        adj=torch.zeros((b,n+9,n+9),dtype=torch.long)
        def encode(board):return None
        for g,board in enumerate(ex):
            spots=[i for i,x in enumerate(board) if x<0]
            assert len(spots)==n
            for a,i in enumerate(spots):
                cnt=Counter(board[j] for j in neighbor[i])
                adj[g,a,:n]=torch.tensor([2*int(j in neighbor[i]) for j in spots])
                adj[g,a,n:]=torch.tensor([3+cnt[d] for d in range(9)])
            adj[g,n:,:n]=adj[g,:n,n:].T
    adj.diagonal(dim1=1,dim2=2).fill_(1)
    return adj,encode
@torch.inference_mode()
def replay(task,rule,state,ex,n,key):
    b=len(ex);k=9 if task=='sudoku' else 2
    def lin(x,key):return f.linear(x,state[key+'.weight'],state.get(key+'.bias'))
    def norm(x,key):return f.layer_norm(x,[32],state[key+'.weight'],state[key+'.bias'])
    adj,encode=tensors(task,ex,n)
    ix=torch.arange(b)
    grid=torch.sort(torch.rand((b,n),generator=rng(key+300000000)),dim=1).values
    board=torch.full((b,n),k)
    if rule=='nar':board=torch.randint(0,k,(b,n),generator=rng(key+160000000))
    unif=torch.rand((n,b,n),generator=rng(key))
    select=torch.rand((n,b),generator=rng(key+500000000))
    changed=0
    for j in range(n):
        h=state['color.weight'][board]+state['clue.weight'][0]
        if task=='sudoku':
            digits=state['color.weight'][:9]+state['clue.weight'][1]
            h=torch.cat([h,digits.repeat(b,1,1)],1)
        else:h=h+lin(encode(board),'proj')
        h=h+lin(grid[:,j,None,None],'clock')
        for l in [0,1]:
            p=f'layers.{l}.'
            q,k0,v=lin(norm(h,p+'ln'),p+'qkv').chunk(3,dim=-1)
            q,k0,v=[a.reshape(b,h.shape[1],4,8).transpose(1,2) for a in (q,k0,v)]
            att=torch.matmul(q,k0.transpose(-1,-2))/math.sqrt(8)
            att=att+state[p+'bias'][adj].permute(0,3,1,2)
            ctx=torch.matmul(f.softmax(att,-1),v).transpose(1,2).flatten(2)
            h=h+lin(ctx,p+'o')
            h=h+lin(f.gelu(lin(norm(h,p+'ff.0'),p+'ff.1')),p+'ff.3')
        y=norm(h[:,:n], 'norm')
        z=lin(y,'head')
        if rule!='nar':
            free=board.eq(k)
            assert (free.sum(1)==n-j).all()
            if rule=='order':
                score=torch.where(free,lin(y,'site').squeeze(-1),-torch.inf)
                probs=f.log_softmax(score,dim=1).double().exp()
                assert (probs[~free]==0).all()
                cdf=probs.cumsum(1)
                loc=torch.searchsorted(cdf,(select[j]*cdf[:,-1]).unsqueeze(1),right=True).flatten()
            else:loc=ix*0+j
            assert free[ix,loc].all()
            lp=f.log_softmax(z[ix,loc],dim=-1)
            cdf=lp.exp().cumsum(1)[:,:-1].contiguous()
            value=torch.searchsorted(cdf,unif[j,ix,loc,None],right=True).flatten()
            board[ix,loc]=value
            changed+=int((loc!=j).sum())
        else:
            here=board.unsqueeze(2)==torch.arange(k)
            total=torch.where(here,0.,z.exp()).sum(-1,keepdim=True)
            logp=torch.where(here,-total,z-total.log()+torch.log(-torch.expm1(-total)))
            probs=logp.exp()
            assert torch.isfinite(probs).all() and (probs.sum(2)-1).abs().max()<1e-4
            cdf=probs.cumsum(2)[:,:,:-1].contiguous()
            board=torch.searchsorted(cdf,unif[j].unsqueeze(-1),right=True).squeeze(-1)
    assert ((0<=board)&(board<k)).all()
    return board.tolist(),changed
def runjob(args):
    task,rule,seed=args
    saved=torch.load(f'runs/{task}-{rule}-{seed}-2400.pt',map_location='cpu',weights_only=True)
    assert (saved['task'],saved['seed'],saved['rule'],saved['batch'])==(task,seed,rule,2400)
    inputs=json.loads(Path('eval.json').read_text())[task]
    if task=='sat':
        for name,(n,raw) in inputs.items():
            inputs[name]=(n,[[[(v//2+1)*(-1 if v&1 else 1) for v in cl] for cl in c] for c in raw])
        for n,m in [(20,91),(50,218)]:inputs[f'uf{n}-{m}']=(n,formulas(n,m))
    hard=defaultdict(list)
    if task=='sudoku':
        for i,text in enumerate(Path('top95.txt').read_text().splitlines()):
            hard[text.count('.')].append((i,[-1 if c=='.' else int(c)-1 for c in text]))
    out={};steps=changes=0
    def batch(panel,ex,ids,n,r,key):
        nonlocal changes,steps
        solutions,delta=replay(task,rule,saved['actor'],ex,n,key)
        steps+=len(ex)*n;changes+=delta
        for i,problem,result in zip(ids,ex,solutions):
            out[panel,r,i]=(''.join(map(str,result)),int(valid(task,problem,result)))
    for j,(panel,(n,raw)) in enumerate(inputs.items()):
        for r in range(1 if panel.startswith('uf') else 4):
            for lo in range(0,len(raw),64):
                group=raw[lo:lo+64]
                key=30000000+seed*2000000+j*50000+r*5000+lo
                batch(panel,group,range(lo,lo+len(group)),n,r,key)
    for n,items in hard.items():
        ids,examples=zip(*items)
        for r in range(4):
            batch('top95',examples,ids,n,r,170000000+1900000*seed+200*n+r)
    rows=[]
    paths=[f'scores/{task}-{rule}-{seed}-2400.csv']
    if task=='sudoku':paths.append(f'scores/hard-{rule}-{seed}.csv')
    original={}
    for path in paths:
        with open(path) as f:
            for d in csv.DictReader(f):
                original[d['panel'],int(d['rep']),int(d['index'])]=(d['assignment'],int(d['solved']))
    assert out.keys()==original.keys()
    mismatch=[sum(out[t][i]!=original[t][i] for t in out) for i in (0,1)]
    rows.append([task,rule,seed,'all',len(out),sum(a[1] for a in out.values()),steps,changes,*mismatch])
    print(*rows,flush=True)
    return rows
if __name__=='__main__':
    tasks=[(task,rule,s) for s in SEEDS for task in ['sat','sum','sudoku'] for rule in ['order','fixed','nar']]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 5) as ex:
        with open('replay.csv','w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['task','rule','seed','panel','attempts','solved','calls_all_panels','non_index_writes_all_panels','assignment_differences','score_differences'])
            for rows in ex.map(runjob,tasks):w.writerows(rows);f.flush()
