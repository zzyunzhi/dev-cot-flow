"""Secondary tests. Fixed-clock validation curves and additional editor compute."""
import csv,time,sys
from pathlib import Path
from score import load,trial,PANELS,OFFSET,ARMS,SEEDS,mode
from measure import TEST_SIZES,BUDGETS,panel
import json, torch

def validate(net,a,s,j):
    for n,file in PANELS['validation']:
        for d,graphs in json.loads(Path(file).read_text()).items():
            e=torch.tensor([g[2] for g in graphs])
            wins=0
            for rep in range(4):
                key=OFFSET['validation']+1900000*s+30000*n+rep*100+5000*int(d=='sparse')
                wins+=int(trial(net,mode(a),e,n,n-1,key,'random').sum())
            yield [a,s,j,n,d,wins,len(e)*4]
def budgets(net,a,s):
    for n in TEST_SIZES:
        edges=panel(n,'dense')
        key=OFFSET['original']+1900000*s+30000*n
        for k in BUDGETS:
            parts=[trial(net,'flow',edges[lo:lo+48],n,k,key+lo,'random') for lo in range(0,len(edges),48)]
            wins=torch.cat(parts)
            yield [a,s,n,k,int(wins.sum()),len(edges),''.join(map(str,wins.long().tolist()))]
def task(a,s,j):
    path=Path('extra')/f'{a}-{s}-{j}.csv'
    if path.exists():return
    net=load(a,s,j)
    with open(path.with_suffix('.tmp'),'w',newline='') as f:
        w=csv.writer(f)
        if j==2400:
            w.writerow('arm seed n calls valid trials outcomes'.split())
            it=budgets(net,a,s)
        else:
            w.writerow('arm seed batch n density valid trials'.split())
            it=validate(net,a,s,j)
        for row in it:
            w.writerow(row)
            f.flush()
    path.with_suffix('.tmp').replace(path)

if __name__=='__main__':
    Path('extra').mkdir(exist_ok=True)
    jobs=[(a,s,j) for j in (2400,400,800,1200,1600,2000) for a in ARMS for s in SEEDS if j!=2400 or mode(a)=='flow']
    while jobs:
        for a,s,j in jobs.copy():
            p=Path(f'runs/{a}-{s}-{j}.pt')
            if p.exists() and time.time()-p.stat().st_mtime>2:
                start=time.monotonic()
                task(a,s,j)
                jobs.remove((a,s,j))
                if j==2400 or len(jobs)%10==0:print(a,s,j,round(time.monotonic()-start,1),len(jobs),'remaining',flush=True)
                break
        else:time.sleep(5)
