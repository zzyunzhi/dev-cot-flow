"""Check the SAT representation, oracle, data split and all training traces."""
import hashlib,csv,math,json,sys
from pathlib import Path
from collections import defaultdict
import torch
from logic import Formula,product
from train import inputs,check
from mixed import stream
from evaluate import ARMS,SEEDS,get,ar_actor,parallel_actor,MODE

def check_oracle():
    parts=json.loads(Path('formulas.json').read_text())
    held=set()
    for k,sets in parts.items():
        n=int(k)
        for d,examples in sets.items():
            for c in examples:
                assert len(c)==len(set((i,j) for i,j,x,y in c))
                assert len(c)==((4*n+1)//3 if d=='sparse' else (55*n+12)//24)
                f=Formula(n,c)
                assert f.possible() and f.scc_ok()
                t=(n,str(c))
                assert t not in held
                held.add(t)
    print('Held-out satisfiable formulas confirmed with two solvers:',len(held))
    successes=defaultdict(int)
    total=defaultdict(int)
    enumerated=0
    for seed in SEEDS:
        for j,n,e,key in stream(seed):
            if n==6 and enumerated<300:
                assignments=torch.tensor([(0,)+x for x in product(range(2),repeat=5)])
                a=inputs(e,n)
                for pos,c in enumerate(e.tolist()):
                    f=Formula(n,c)
                    good=[f.witness(x) for x in assignments.tolist()]
                    assert good==check(assignments,e[pos:pos+1].expand(32,-1,-1)).tolist()
                    assert any(good)==f.possible()==f.scc_ok()
                    for i,k,b,v in c:
                        assert a[pos,i,k]==2+2*b+v and a[pos,k,i]==2+2*v+b
                    # Cross-check the one-step oracle for all prefixes in index order.
                    for length in range(1,7):
                        for extra in product(range(2),repeat=length-1):
                            prefix=(0,)+extra
                            known=sum(1<<(2*i+b) for i,b in enumerate(prefix))
                            consistent=any(ok for x,ok in zip(assignments.tolist(),good) if tuple(x[:length])==prefix)
                            assert (f.scc_ok() and f.propagate(0,known)!=-1)==consistent
                    enumerated+=1
            for c in e.tolist():
                assert (n,str(c)) not in held
                f=Formula(n,c)
                valid=f.possible()
                assert valid==f.scc_ok()
                total[n]+=1
                successes[n]+=int(valid)
    print('Exhaustively verified',enumerated,'six-variable formulas. No exact training/test overlap.')
    print('Fraction of satisfiable training instances by size:',[(n,successes[n]/total[n]) for n in sorted(total)])
    print('Total satisfiable:',sum(successes.values()),'out of',sum(total.values()))

def check_fits():
    mx=0.
    for s in SEEDS:
        digests=[hashlib.sha256(e.numpy().tobytes()).hexdigest()[:20] for _,n,e,_ in stream(s)]
        base=None;critic=None
        for a in ARMS:
            with open(f'runs/{a}-{s}.csv') as f:history=list(csv.DictReader(f))
            assert len(history)==2400 and [x['digest'] for x in history]==digests
            assert sum(int(x['nfe']) for x in history)==1459200
            mx=max(mx,max(float(x['rescore_error']) for x in history))
            assert all(math.isfinite(float(v)) for r in history for k,v in r.items() if k!='digest' and v)
            d=torch.load(f'runs/{a}-{s}-0.pt',weights_only=True)
            w={k.removeprefix('actor.'):v for k,v in d['actor'].items()}
            if base is None:base=w
            for k,v in base.items():
                if k!='head.1.bias':assert torch.equal(v,w[k])
            if 'value' in d:
                if critic is None:critic=d['value']
                else:assert all(torch.equal(v,critic[k]) for k,v in d['value'].items())
            m=get(a,s,2400)
            print(a,s,'parameters',sum(t.numel() for t in m.parameters()))
    assert mx<.01
    print('Maximum rollout/rescoring error',mx)
if __name__=='__main__':
    if '--fits' in sys.argv:check_fits()
    else:check_oracle()
