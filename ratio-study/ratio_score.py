"""Re-evaluate fixed final checkpoints, using the paired §4.4 graph panels and keys."""
import csv
import json
from pathlib import Path
import sys
from ratio_fit import ARMS, SEEDS, OUT
import torch
from credit import actor
from measure import trial

torch.set_num_threads(1)
SUITES = {'original': (70000000, [(24, 'fresh.json'), (40, 'forty.json')]),
          'replication': (590000000, [(n,f'new-{n}.json') for n in (24,40)]),
          'validation': (430000000, [(n,f'val-{n}.json') for n in (14,22,34)])}

@torch.inference_mode()
def evaluate(arm, seed):
    base = OUT / f'{arm}-{seed}'
    data = torch.load(base.with_suffix('.pt'),map_location='cpu',weights_only=True)
    assert (data['arm'],data['seed'],data['batch']) == (arm,seed,2400)
    model = actor(seed,2).eval()
    model.load_state_dict(data['actor'])
    assert all(p.isfinite().all() for p in model.parameters())
    rows = []
    for suite,(offset,panels) in SUITES.items():
        for n,name in panels:
            graphsets = json.loads(Path(name).read_text())
            assert set(graphsets)=={'dense','sparse'}
            for density,graphs in graphsets.items():
                assert all(g[0]==i and g[1]==n for i,g in enumerate(graphs))
                edges = torch.tensor([g[2] for g in graphs])
                for rep in range(4):
                    key = offset+1900000*seed+30000*n+rep*100+5000*int(density=='sparse')
                    for lo in range(0,len(edges),48):
                        e = edges[lo:lo+48]
                        success = trial(model,'flow',e,n,n-1,key+lo,'random')
                        rows.append([suite,n,density,n-1,rep,lo,len(e),int(success.sum()),
                                     ''.join(map(str,success.long().tolist()))])
    with base.with_suffix('.scores.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('suite n density calls rep first_graph graphs wins results'.split())
        writer.writerows(rows)
    print(arm,seed,'checked',sum(r[6] for r in rows),'individual trials',flush=True)

if __name__=='__main__':
    for seed in SEEDS:
        for arm in ARMS:
            base=OUT/f'{arm}-{seed}'
            if '--ready' in sys.argv and (not base.with_suffix('.pt').exists() or base.with_suffix('.scores.csv').exists()):
                continue
            evaluate(arm,seed)
