"""Task generators. Only the final-assignment checker is used by training."""
import itertools,random,hashlib,json,math,tarfile,re
from functools import lru_cache
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
torch.set_num_threads(1)
SEEDS=(11,23,47)
TASKS=('sum','sudoku','sat')
RULES=('fixed','order','nar')
SIZES={'sat':(6,9,12,15),'sum':(6,9,12,15),'sudoku':(1,2,3,4,5,6,8,10)}
STEPS=2400
GROUPS=8
DRAWS=8
K={'sum':2,'sudoku':9,'sat':2}
def peers(i,j):
    return (i!=j) and (i//9==j//9 or i%9==j%9 or (i//27,i%9//3)==(j//27,j%9//3))
PEERS=np.array([[peers(i,j) for j in range(81)] for i in range(81)])
UNITS=np.array([[9*i+j for j in range(9)] for i in range(9)]+[[9*i+j for i in range(9)] for j in range(9)]+[[27*i+3*j+9*u+v for u in range(3) for v in range(3)] for i in range(3) for j in range(3)])
def grid(r):
    # Generate a complete board by randomized depth-first search with minimum domain size.
    x=[-1]*81
    used=[0]*27
    def visit(t):
        if t==81:return True
        smallest=10
        choices=[]
        for i in range(81):
            if x[i]>=0:continue
            u=i//9;v=9+i%9;b=18+3*(i//27)+i%9//3
            avail=511^(used[u]|used[v]|used[b])
            ct=avail.bit_count()
            if not ct:return False
            if ct<smallest:smallest=ct;choices=[]
            if ct==smallest:choices.append((i,u,v,b,avail))
        i,u,v,b,avail=r.choice(choices)
        digits=[d for d in range(9) if (avail>>d)&1]
        r.shuffle(digits)
        for d in digits:
            x[i]=d
            for j in (u,v,b):used[j]|=1<<d
            if visit(t+1):return True
            x[i]=-1
            for j in (u,v,b):used[j]^=1<<d
        return False
    assert visit(0)
    return x
def make_grids():
    # Neither solutions nor solution labels are supplied at training time.
    for s in (*SEEDS,0):
        path=Path(f'grids-{s}.npy')
        if path.is_file():continue
        r=random.Random(8021704+s)
        a=np.asarray([grid(r) for _ in range(512 if s else 128)],dtype=np.int64)
        assert np.all(np.sort(a[:,UNITS],axis=2)==np.arange(9))
        np.save(path,a)
    union=np.concatenate([np.load(f'grids-{s}.npy') for s in (*SEEDS,0)])
    assert len(np.unique(union,axis=0))==len(union)
@lru_cache(None)
def solutions(s):return np.load(f'grids-{s}.npy')
def sudoku(n,r,s,idx=None):
    full=solutions(s)[r.randrange(len(solutions(s))) if idx is None else idx].copy()
    full[r.sample(range(81),n)]=-1
    return full.tolist()
def subset(n,r,M=15):
    a=[r.randint(1,M) for _ in range(n)]
    sel=r.randint(1,(1<<n)-2)
    t=sum(x for i,x in enumerate(a) if (sel>>i)&1)
    return [M,t,*a]
@lru_cache(None)
def bank(n):
    return [[2*i+a,2*j+b,2*k+c] for i,j,k in itertools.combinations(range(n),3) for a,b,c in itertools.product(range(2),repeat=3)]
def sat(n,r,m=None):
    return r.sample(bank(n),m or 4*n)
def stream(task,s):
    r=random.Random(801005+s)
    sizes=[n for n in SIZES[task] for _ in range(STEPS//len(SIZES[task]))]
    r.shuffle(sizes)
    r=random.Random(851011+s)
    for j,n in enumerate(sizes,1):
        if task=='sudoku':raw=[sudoku(n,r,s) for _ in range(GROUPS)]
        elif task=='sum':raw=[subset(n,r) for _ in range(GROUPS)]
        else:raw=[sat(n,r) for _ in range(GROUPS)]
        yield j,n,raw,3470000+s*50000+j
def digest(raw):
    return hashlib.sha256(np.asarray(raw,dtype=np.int64).tobytes()).hexdigest()[:20]
def prepare(task,n,raw):
    b=len(raw)
    e=torch.tensor(raw,dtype=torch.long)
    if task=='sudoku':
        cells=e.numpy()
        free=np.where(cells<0)[1].reshape(b,n)
        rr=np.zeros((b,n+9,n+9),dtype=np.int64)
        # Collect fixed clues as 9 context tokens, one per digit.
        # Each relation records how many fixed peers have that digit.
        peer_count=(PEERS[free].astype(np.int64)@(cells[:,:,None]==np.arange(9)).astype(np.int64))
        assert peer_count.max()<=3
        rr[:,:n,:n]=2*PEERS[free[:,:,None],free[:,None,:]]
        rr[:,n:,:n]=(3+peer_count).transpose(0,2,1)
        rr[:,:n,n:]=3+peer_count
        rel=torch.from_numpy(rr)
        rel.diagonal(dim1=1,dim2=2).fill_(1)
        return rel,e,torch.from_numpy(free.copy())
    rel=torch.eye(n,dtype=torch.long)[None].expand(b,n,n).clone()
    if task=='sum':
        m=e[:,0:1].float()
        feats=torch.stack([e[:,2:]/m,(e[:,1:2]/(n*m)).expand(-1,n),torch.full((b,n),1/n)],2)
        return rel,e,feats
    clauses=e//2
    for a,b0 in ((0,1),(0,2),(1,2)):
        i,j=clauses[:,:,a],clauses[:,:,b0]
        idx=torch.arange(b)[:,None]
        rel[idx,i,j]=2
        rel[idx,j,i]=2
    return rel,e,clauses
def repeat(batch,k):
    return tuple(t.repeat_interleave(k,0) for t in batch)
def check(task,x,batch):
    rel,e,aux=batch
    if task=='sat':
        y=x.gather(1,aux.flatten(1)).view_as(e)
        return (y!=(e%2)).any(-1).all(-1)
    if task=='sum':return ((x*e[:,2:]).sum(-1)==e[:,1])
    y=e.scatter(1,aux,x)
    return (y[:,torch.from_numpy(UNITS)].sort(-1).values==torch.arange(9)).flatten(1).all(-1)
def read_satlib(filename,n,m):
    out=[]
    with tarfile.open(filename,'r:gz') as z:
        fs=[t for t in z if t.isfile() and t.name.endswith('.cnf')]
        assert len(fs)==1000
        fs.sort(key=lambda t:int(re.search(r'-(\d+)\.cnf',t.name)[1]))
        for f in fs:
            cs=[]
            for l in z.extractfile(f).read().decode('ascii').splitlines():
                s=l.strip()
                if not s or s[0] in 'cp':continue
                if s[0]=='%':break
                a,b,c,q=map(int,s.split())
                assert q==0 and len({abs(a),abs(b),abs(c)})==3 and all(1<=abs(v)<=n for v in (a,b,c))
                cs.append([2*(abs(v)-1)+int(v<0) for v in (a,b,c)])
            assert len(cs)==m
            out.append(cs)
    return out
if __name__=='__main__':make_grids()
