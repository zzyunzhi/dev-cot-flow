"""Independent final validity checks, split audit and training checks."""
from hard import *
from statistics import mean
from itertools import product
def valid(task,example,x):
    if task=='sum':
        scale,t,*w=example
        assert len(x)==len(w)
        return sum(a for a,v in zip(w,x) if v)==t
    if task=='sat':
        return all(any(x[lit//2]!=lit%2 for lit in clause) for clause in example)
    assert len(x)==example.count(-1)
    draw=iter(x)
    board=[next(draw) if c<0 else c for c in example]
    for i in range(9):
        lines=[board[i*9:i*9+9],board[i::9],[board[27*(i//3)+3*(i%3)+9*u+v] for u,v in product(range(3),repeat=2)]]
        if not all(len(set(line))==9 for line in lines):return False
    return True
def satlib_valid():
    # Check raw DIMACS signs and file indices separately from the input parser.
    for n,m in [(20,91),(50,218)]:
        name=f'uf{n}-{m}'
        _,cs=panels('sat')[name]
        with tarfile.open(name+'.tar.gz','r:gz') as z:
            ids=set()
            for member in z:
                if member.isfile() and member.name.endswith('.cnf'):
                    i=int(member.name[:-4].rsplit('-',1)[-1])-1
                    ids.add(i)
                    raw=z.extractfile(member).read().decode('ascii')
                    original=[[int(k) for k in l.split()[:3]] for l in raw.split('%')[0].strip().splitlines() if re.match(r'^\s*-?\d',l)]
                    converted=[[(1-2*(v%2))*(v//2+1) for v in clause] for clause in cs[i]]
                    assert original==converted and len(converted)==m
            assert ids==set(range(1000))
        print(name,'all DIMACS files, indices and signs confirmed',flush=True)
def train_inputs():
    for t in TASKS:
        allset=set()
        def key(c):
            if t=='sat':return tuple(sorted(tuple(sorted(cl)) for cl in c))
            return tuple(c)
        for label,(n,examples) in panels(t).items():
            for x in examples:allset.add(key(x))
        checked=0
        for s in SEEDS:
            for j,n,rr,k in stream(t,s):
                assert all(key(r) not in allset for r in rr)
                if j>50:continue
                if t=='sat':
                    a=prepare(t,n,rr)
                    x=torch.randint(2,(len(rr),n))
                    features=clause_features(x,a[1],a[2])
                    assert (features.sum((1,2))==12*n).all()
                    for i,c in enumerate(rr):
                        expected=torch.zeros(n,42)
                        for clause in c:
                            for li in clause:
                                v=li//2
                                lo,hi=sorted(3*(q%2)+int(x[i,q//2]) for q in clause if q!=li)
                                expected[v,(li%2)*21+hi*(hi+1)//2+lo]+=1
                        assert torch.equal(expected,features[i])
                if t=='sudoku':
                    rel,e,aux=prepare(t,n,rr)
                    for q,board in enumerate(rr):
                        for i,pos in enumerate(aux[q].tolist()):
                            expected=[sum(board[r]==d and peers(pos,r) for r in range(81)) for d in range(9)]
                            assert expected==(rel[q,i,n:]-3).tolist()
                            assert all(peers(pos,r)==(int(rel[q,i,k])==2) for k,r in enumerate(aux[q].tolist()))
                k=K[t]
                x=torch.randint(k,(len(rr),n))
                ok=check(t,x,prepare(t,n,rr))
                assert [valid(t,r,y.tolist()) for r,y in zip(rr,x)]==ok.tolist()
                checked+=len(rr)
        print(t,len(allset),'distinct held-out instances, no exact overlap,',checked,'inputs audited',flush=True)
    satlib_valid()
    a=np.concatenate([solutions(s) for s in (*SEEDS,0)])
    assert len(a)==len(np.unique(a,axis=0))
    assert np.all(np.sort(a[:,UNITS],axis=2)==np.arange(9))
    print('All Sudoku solution grids valid and disjoint across splits',flush=True)
def audit_runs():
    hardboards=dict(row for group in hard().values() for row in group)
    for t in TASKS:
        num=0;maxerr=0
        for s in SEEDS:
            log=[(n,digest(raw)) for j,n,raw,key in stream(t,s)]
            ref=None
            for r in RULES:
                path=f'runs/{t}-{r}-{s}'
                hist=read(path+'.csv')
                assert [(int(x['n']),x['digest']) for x in hist]==log
                assert len(hist)==STEPS and sum(int(x['n']) for x in hist)==STEPS*mean(SIZES[t])
                assert all(math.isfinite(float(x['norm'])) for x in hist)
                maxerr=max(maxerr,max(float(x['rescore']) for x in hist))
                net=get(t,r,s,0)
                params=net.state_dict()
                if ref is None:ref=params
                for key,w in ref.items():
                    if key!='head.bias':assert torch.equal(w,params[key])
                for j in range(400,STEPS+1,400):
                    rows=read(f'scores/{t}-{r}-{s}-{j}.csv')
                    if j==STEPS and t=='sudoku':rows+=read(f'scores/hard-{r}-{s}.csv')
                    assert len(rows)==len(set((a['panel'],a['rep'],a['index']) for a in rows))
                    for row in rows:
                        a=row['panel'];i=int(row['index']);solution=list(map(int,row['assignment']))
                        assert len(solution)==int(row['n']) and all(0<=v<K[t] for v in solution)
                        ex=hardboards[i] if a=='top95' else panels(t)[a][1][i]
                        assert valid(t,ex,solution)==bool(int(row['solved']))
                    num+=len(rows)
        print(t,'checked',num,'outputs, matched training streams, max log p difference',maxerr,flush=True)
if __name__=='__main__':
    if '--runs' in sys.argv:audit_runs()
    else:train_inputs()
