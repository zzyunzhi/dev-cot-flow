"""Rescore the original held-out 24-vertex panel at matched checkpoints for every method."""
from pathlib import Path
import os,csv,sys
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from score import mode,load,ARMS,SEEDS,OFFSET
from measure import trial,panel
out=Path('color-learning.csv').resolve()
os.chdir(root)
with open(out,'x',newline='') as f:
    w=csv.writer(f);w.writerow('arm seed batch train_rate dense24 validation'.split())
    edges=panel(24,'dense')
    for arm in ARMS:
        for s in SEEDS:
            with open(f'runs/{arm}-{s}.csv') as g:history=list(csv.DictReader(g))
            for j in range(400,2401,400):
                net=load(arm,s,j)
                train=sum(int(r['wins']) for r in history[j-100:j])/6400
                passed=0
                for rep in range(4):
                    key=OFFSET['original']+1900000*s+30000*24+rep*100
                    for lo in (0,48):
                        passed+=int(trial(net,mode(arm),edges[lo:lo+48],24,23,key+lo,'random').sum())
                if j==2400:
                    with open(f'scores/{arm}-{s}/scores.csv') as g:
                        raw=list(csv.DictReader(g))
                    assert passed==sum(int(r['wins']) for r in raw if r['suite']=='original' and r['density']=='dense' and r['n']=='24')
                    val=sum(int(r['wins']) for r in raw if r['suite']=='validation')/576
                else:
                    with open(f'extra/{arm}-{s}-{j}.csv') as g:val=sum(int(r['valid']) for r in csv.DictReader(g))/576
                w.writerow([arm,s,j,train,passed/384,val])
                f.flush()
            print(arm,s,flush=True)
