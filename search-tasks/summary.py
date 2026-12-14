"""Equal weight per seed and instance. Each attempt counts individually."""
from statistics import mean
from pathlib import Path
import math,csv,sys
from collections import defaultdict
def read(path):
    with open(path) as f:return list(csv.DictReader(f))
def write(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
SEEDS=(11,23,47)
TASKS=('sat','sum','sudoku')
RULES=('fixed','order','nar')
VAL=dict(sat='random-12',sum='weights15-16',sudoku='hidden-12')
SIZE=dict(sat=18810,sum=17554,sudoku=17953)
def aggregate():
    rows=[];curves=[]
    for t in TASKS:
        for rule in RULES:
            for s in SEEDS:
                stem=f'{t}-{rule}-{s}'
                key=dict(task=t,rule=rule,seed=s)
                history=read('runs/'+stem+'.csv')
                assert len(history)==2400
                for j in range(400,2401,400):
                    raw=read(f'scores/{stem}-{j}.csv')
                    val=[int(z['solved']) for z in raw if z['panel']==VAL[t]]
                    assert len(val)==(1024 if t=='sum' else 512)
                    h=history[j-100:j]
                    curves.append(dict(**key,batch=j,training=mean(int(x['wins']) for x in h)/64,
                        mixed=mean(int(x['mixed']) for x in h)/8,heldout=mean(val)))
                    if j==2400:
                        if t=='sudoku':raw+=read(f'scores/hard-{rule}-{s}.csv')
                        stats=defaultdict(list)
                        for z in raw:stats[z['panel']].append(z)
                        assert len(stats)==dict(sat=4,sum=12,sudoku=10)[t]
                        for label,Z in stats.items():
                            count=1 if label.startswith('uf') else 4
                            items=len({z['index'] for z in Z})
                            assert items==len(Z)//count and len(Z)==items*count
                            assert items==(1000 if count==1 else 95 if label=='top95' else 256 if t=='sum' else 128)
                            rows.append(dict(**key,panel=label,instances=items,replicates=count,
                               wins=sum(int(z['solved']) for z in Z),success=mean(int(z['solved']) for z in Z)))
    write('results-by-seed.csv',rows)
    write('curves.csv',curves)
    controls=read('controls.csv')
    table=[]
    for panel in dict.fromkeys(z['panel'] for z in rows):
        data=[z for z in rows if z['panel']==panel]
        ref=[z for z in controls if z['panel']==panel]
        assert len(ref)==data[0]['instances']
        r={k:data[0][k] for k in ('task','panel','instances','replicates')}
        for rule in RULES:
            values=[z['success'] for z in data if z['rule']==rule]
            assert len(values)==3
            r[rule]=mean(values);r[rule+'_lo']=min(values);r[rule+'_hi']=max(values)
        r['heuristic']=mean(float(z['heuristic']) for z in ref)
        r['uniform']=mean(float(z['uniform']) for z in ref) if r['task']=='sum' else ''
        table.append(r)
        print(panel,' '.join(f'{r[k]:.2%}' for k in (*RULES,'heuristic')),flush=True)
    write('results.csv',table)
if __name__=='__main__':aggregate()
