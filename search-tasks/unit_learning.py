"""Track response to changing one clause throughout training on dense 40-variable 2-SAT."""
import unit
from unit import SEEDS,mean,output,write,root
import csv
def checkpoints():
    get=unit.get
    rows=[]
    for j in range(0,2401,400):
        unit.get=lambda arm,s,final:get(arm,s,j)
        for s in SEEDS:
            data=list(unit.edits(40,'dense','order-grpo',s))
            assert len(data)==64
            z=dict(seed=s,batch=j,pairs=len(data))
            for k in ('d_active','d_inactive','right_active','tracks_active'):
                z[k]=mean(row[k] for row in data)
            if j==0:
                assert all(abs(z[k]-1/39)<1e-7 for k in ('d_active','d_inactive'))
                assert z['right_active']==.5
            rows.append(z)
        print(j,*(f'{k} {mean(r[k] for r in rows[-3:]):.2%}' for k in list(z)[3:]),flush=True)
    write(output/'unit-learning.csv',rows)
if __name__=='__main__':checkpoints()
