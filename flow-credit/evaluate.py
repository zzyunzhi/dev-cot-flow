"""Standard-budget evaluation with identical draws to the mixed attention study."""
import sys, csv, json, time
from pathlib import Path
import torch
from credit import actor,ARMS,SEEDS
from measure import trial
SUITES={'validation':[(n,f'val-{n}.json') for n in (14,22,34)],
        'original':[(24,'fresh.json'),(40,'forty.json')],
        'replication':[(n,f'new-{n}.json') for n in (24,40)]}
OFFSET={'validation':430000000,'original':70000000,'replication':590000000}

def restore(arm,seed,j=2400):
    state=torch.load(f'runs/{arm}-{seed}-{j}.pt',weights_only=True,map_location='cpu')
    assert (state['arm'],state['seed'],state['batch'])==(arm,seed,j)
    assert ('value' in state)==arm.startswith('critic')
    net=actor(seed,int(arm[-1]))
    net.load_state_dict(state['actor'])
    assert all(t.isfinite().all() for t in net.parameters())
    return net.eval()

@torch.inference_mode()
def score(arm,seed):
    output=Path('scores')/f'{arm}-{seed}.csv'
    if output.exists():return
    output.parent.mkdir(exist_ok=True)
    net=restore(arm,seed)
    start=time.monotonic()
    with open(output.with_suffix('.tmp'),'w',newline='') as f:
        w=csv.writer(f)
        w.writerow('arm seed suite n density calls graphs draws valid trials counts'.split())
        for suite,specs in SUITES.items():
            for n,panel in specs:
                data=json.loads(Path(panel).read_text())
                for density in ('dense','sparse'):
                    graphs=data[density]
                    assert all(g[0]==i and g[1]==n for i,g in enumerate(graphs))
                    edges=torch.tensor([g[2] for g in graphs])
                    wins=torch.zeros(len(edges),dtype=torch.long)
                    for rep in range(4):
                        key=OFFSET[suite]+1900000*seed+30000*n+rep*100+5000*int(density=='sparse')
                        for lo in range(0,len(edges),48):
                            wins[lo:lo+48]+=trial(net,'flow',edges[lo:lo+48],n,n-1,key+lo,'random')
                    assert wins.min()>=0 and wins.max()<=4
                    w.writerow([arm,seed,suite,n,density,n-1,len(edges),4,int(wins.sum()),len(edges)*4,''.join(map(str,wins.tolist()))])
                    f.flush()
    output.with_suffix('.tmp').rename(output)
    print(arm,seed,'evaluated',round(time.monotonic()-start,1),flush=True)
def worker(seeds):
    pending=[(arm,s) for s in seeds for arm in ARMS]
    while pending:
        for arm,s in pending.copy():
            path=Path(f'runs/{arm}-{s}-2400.pt')
            if path.exists() and time.time()-path.stat().st_mtime>2:
                score(arm,s)
                pending.remove((arm,s))
                break
        else:time.sleep(4)
if __name__=='__main__':worker(list(map(int,sys.argv[1:])) or SEEDS)
