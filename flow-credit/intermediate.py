"""Validation trajectories for visualization. The decision always uses batch 2400."""
import csv, json, time
from pathlib import Path
import torch
from evaluate import OFFSET, SUITES, restore, trial
from credit import SAVE, SEEDS, ARMS

@torch.inference_mode()
def validate(arm,seed,j):
    net=restore(arm,seed,j)
    rows=[]
    for n,path in SUITES['validation']:
        data=json.loads(Path(path).read_text())
        for d in ('dense','sparse'):
            edges=torch.tensor([g[2] for g in data[d]])
            assert len(edges)==24
            wins=0
            for rep in range(4):
                key=OFFSET['validation']+1900000*seed+30000*n+rep*100+5000*int(d=='sparse')
                wins+=int(trial(net,'flow',edges,n,n-1,key,'random').sum())
            rows.append((arm,seed,j,n,d,wins,len(edges)*4))
    return rows

if __name__=='__main__':
    jobs=[(arm,seed,j) for j in SAVE[1:] for seed in SEEDS for arm in ARMS]
    with open('validation-curves.csv','x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['arm','seed','batch','n','density','valid','trials'])
        while jobs:
            for job in jobs.copy():
                a,s,j=job
                p=Path(f'runs/{a}-{s}-{j}.pt')
                if p.exists() and time.time()-p.stat().st_mtime>2:
                    w.writerows(validate(a,s,j))
                    f.flush()
                    jobs.remove(job)
                    if len(jobs)%12==0:print('finished',72-len(jobs),'of',72,flush=True)
                    break
            else:time.sleep(3)
