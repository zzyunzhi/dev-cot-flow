"""Look for split collisions on raw data and on the encoded Sudoku inputs."""
from domains import *
import csv,collections
from itertools import groupby,permutations,product
def invariants(cs,n=12):
    counts=np.bincount(np.array(cs).reshape(-1),minlength=2*n)
    # Renaming a variable and/or complementing its value can only permute these pairs.
    return tuple(sorted(tuple(sorted(a)) for a in counts.reshape(-1,2)))
def sat_checks(data):
    test={invariants(c) for c in data['sat']['random-12'][1]}
    assert len(test)==128
    for seed in SEEDS:
        train=[invariants(c) for _,n,rows,_ in stream('sat',seed) if n==12 for c in rows]
        assert not set(train)&test
        print('3-SAT',seed,len(train),'size-12 draws, no shared variable polarity-count signatures',flush=True)
    assert not set(SIZES['sum'])&{n for n,_ in data['sum'].values()}
    assert not set(SIZES['sat'])&{16,20,50}
    print('Other 3-SAT panels and all Subset Sum panels have unseen sizes.',flush=True)
def board_signature(raw):
    # Fully visible intercalates in each pair of rows and each pair of columns.
    # Invariant to Sudoku row, column, digit symmetries and transposition.
    g=np.array(raw).reshape(-1,9,9)
    def half(t):
        i,j=np.triu_indices(9,k=1)
        a=t[:,i];b=t[:,j]
        # An intercalate has the same two visible digits in swapped positions.
        hit=(a[:,:,None,:]==b[:,:,:,None])&(a[:,:,None,:]>=0)
        ct=(hit&hit.transpose((0,1,3,2))).sum((2,3))//2
        z=(t<0).sum(-1)
        pairs=np.zeros((len(g),9,9),dtype=int)
        pairs[:,i,j]=ct;pairs[:,j,i]=ct
        return [tuple(sorted((int(y),tuple(sorted(row))) for y,row in zip(blank,count))) for blank,count in zip(z.tolist(),pairs.tolist())]
    return [tuple(sorted((a,b))) for a,b in zip(half(g),half(g.transpose(0,2,1)))]
def encode(X,k):
    # Tuple of (adjacency among blanks, fixed-peer counts per digit).
    raw=np.array(X)
    ids=np.where(raw==-1)[1].reshape(len(X),k)
    A=PEERS[ids[:,:,None],ids[:,None,:]].astype(np.int8)
    D=PEERS[ids].astype(np.int8)@(raw[:,:,None]==np.arange(9)).astype(np.int8)
    return [(tuple(map(tuple,a)),tuple(map(tuple,d))) for a,d in zip(A.tolist(),D.tolist())]
def rowsig(pair,symbol):
    a,d=pair
    chk=[(sum(row),tuple(sorted(x) if symbol else x)) for row,x in zip(a,d)]
    return [(p,tuple(sorted(chk[j] for j,v in enumerate(a[i]) if v))) for i,p in enumerate(chk)]
def canon(pair,symbol=False):
    a,d=pair
    f=rowsig(pair,symbol)
    groups=[list(permutations(g)) for _,g in groupby(sorted(range(len(a)),key=f.__getitem__),key=f.__getitem__)]
    best=None
    for item in product(*groups):
        perm=sum(item,())
        aa=tuple(a[i][j] for i in perm for j in perm)
        dd=tuple(d[i] for i in perm)
        if symbol:dd=tuple(sorted(zip(*dd)))
        key=aa,dd
        if best is None or key<best:best=key
    return best
def sudoku(data):
    assert set(SIZES['sudoku'])&{n for n,rows in data['sudoku'].values()}=={4,8}
    out=[]
    flags=[]
    for k in (4,8):
        cases=data['sudoku'][f'hidden-{k}'][1]
        test=encode(cases,k)
        testboards=board_signature(cases)
        for seed in SEEDS:
            train=[g for _,size,rows,_ in stream('sudoku',seed) if size==k for g in rows]
            sig=set()
            for ix in range(0,len(train),100):
                sig.update(board_signature(train[ix:ix+100]))
            assert not sig.intersection(testboards)
            encoded=encode(train,k)
            raw=set(encoded)
            hits=[int(p in raw) for p in test]
            levels=[hits]
            for symbol in (False,True):
                target={tuple(sorted(rowsig(t,symbol))) for t in test}
                train_canon={canon(e,symbol) for e in encoded if tuple(sorted(rowsig(e,symbol))) in target}
                levels.append([int(canon(e,symbol) in train_canon) for e in test])
            for i,z in enumerate(zip(*levels)):
                assert list(z)==sorted(z)
                flags.append(dict(seed=seed,blanks=k,index=i,exact=z[0],any_blank_order=z[1],any_blank_order_and_digit_permutation=z[2]))
            row=dict(seed=seed,blanks=k,training=len(train),test=len(test),raw_board_signature_matches=0,exact=sum(hits),any_blank_order=sum(levels[1]),any_blank_order_and_digit_permutation=sum(levels[2]))
            print(row,flush=True)
            out.append(row)
    for name,dataset in [('split-check.csv',out),('split-index.csv',flags)]:
        with open(name,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dataset[0]));w.writeheader();w.writerows(dataset)
if __name__=='__main__':
    data=json.loads(Path('eval.json').read_text())
    sat_checks(data);sudoku(data)
