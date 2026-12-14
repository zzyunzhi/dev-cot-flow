"""Validate initialization and training streams."""
from measure import *
from analysis import write,rows
import hashlib
def audit():
    out=[]
    for s in SEEDS:
        expected=[(j,n,hashlib.sha256(e.numpy().tobytes()).hexdigest()[:20],64*(n-1)) for j,n,e,key in mixed.stream(s)]
        for mode in MODES:
            for a in ARCH:
                fresh=mixed.create(mode,s).state_dict()
                init=load(mode,a,s,step=0).state_dict()
                final=load(mode,a,s,step=2400).state_dict()
                assert fresh.keys()==init.keys()==final.keys()
                assert all(torch.equal(t,init[k]) for k,t in fresh.items())
                assert any(not torch.equal(init[k],final[k]) for k in init)
                logs=rows(prefix(mode,a,s).with_suffix('.csv'))
                digest='graph_digest'
                err='max_rescore_error'
                assert [(int(r['batch']),int(r['n']),r[digest],int(r['nfe'])) for r in logs]==expected
                assert all(int(r['updated'])==int(mode!='flow' or int(r['mixed'])>0) for r in logs)
                maxerr=max(float(r[err]) for r in logs)
                assert maxerr<.01
                out.append(dict(policy=mode,variant=a,seed=s,fresh_match=1,batches=len(logs),batches_with_update=sum(int(r['updated']) for r in logs),calls=sum(int(r['nfe']) for r in logs),max_logp_error=maxerr))
    write(ROOT/'audit.csv',out)
    print(len(out),'complete, newly initialized models checked')

if __name__=='__main__':audit()
