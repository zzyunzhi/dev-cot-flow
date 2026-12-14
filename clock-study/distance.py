"""Hold the legal/viable branching factor fixed and compare near and distant contradictions."""
import csv,torch
from reach import auditor
from audit import states
from compare import DATA
def labels():
    g,a,x,j,v,l=states()
    which=-1;counts={}
    for q in range(len(g)):
        i=int(g[q]);write=int(j[q])
        if i!=which:
            check=auditor(DATA['dense'][i][2],24);which=i
        radius=delay=-1
        if int(l[q].sum())==2 and int(v[q].sum())==1:
            bad=int((l[q]&~v[q]).nonzero().item())
            row=x[q,:write].tolist()+[bad]+[0]*(23-write)
            reason,fail,radius,delay=check(row)
            assert reason=='dead_end' and fail==write
        yield i,write+1,radius,delay
if __name__=='__main__':
    meta=list(labels())
    with open('critical.csv') as src,open('distance.csv','w') as f:
        r=csv.reader(src);w=csv.writer(f)
        w.writerow(next(r)+['radius','delay','prefix_index'])
        for k,row in enumerate(r):
            idx=k%len(meta);i,j,radius,delay=meta[idx]
            assert (int(row[3]),int(row[4]))==(i,j)
            if radius>=0:w.writerow(row+[radius,delay,idx])
        assert k+1==len(meta)*12
