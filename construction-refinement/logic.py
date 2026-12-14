"""Exact offline checks for clauses (X_i != a) OR (X_j != b). No actor imports this module."""
from itertools import combinations,product
from random import Random
from pathlib import Path
import csv,json
class Formula:
    def __init__(self,n,clauses):
        self.n=n
        self.clauses=clauses
        out=[0]*(2*n)
        for i,j,a,b in clauses:
            out[2*i+a]|=1<<(2*j+1-b)
            out[2*j+b]|=1<<(2*i+1-a)
        self.out=out
        self.even=((1<<(2*n))-1)//3
    def propagate(self,bits,front):
        while front:
            v=front&-front
            front-=v
            k=v.bit_length()-1
            if bits&(1<<(k^1)):return -1
            bits|=v
            front|=self.out[k]&~bits
        return bits
    def possible(self,bits=1):
        bits=self.propagate(0,bits)
        if bits==-1:return False
        if (bits|(bits>>1))&self.even==self.even:return True
        # Branch on an unassigned variable and propagate forced values.
        idx=(self.even&~(bits|(bits>>1)))
        v=idx&-idx
        return self.possible(bits|v) or self.possible(bits|(v<<1))
    def closure(self):
        reach=[out|(1<<i) for i,out in enumerate(self.out)]
        for i,m in enumerate(reach):
            bit=1<<i
            for j in range(len(reach)):
                if reach[j]&bit:reach[j]|=m
        return reach
    def scc_ok(self):
        reach=self.closure()
        return self.propagate(0,1)!=-1 and not any((reach[i]&(1<<(i+1))) and (reach[i+1]&(1<<i)) for i in range(0,len(reach),2))
    def forces(self,x):
        local=[0]*self.n
        for i,j,a,b in self.clauses:
            if x[i]==a:local[j]|=1<<b
            if x[j]==b:local[i]|=1<<a
        return local
    def witness(self,x):
        return all(x[i]!=a or x[j]!=b for i,j,a,b in self.clauses)

def random_formula(n,m,rng,pairs):
    return [[i,j,rng.randrange(2),rng.randrange(2)] for i,j in sorted(rng.sample(pairs,m))]
def build():
    reserved=set()
    panels={}
    log=[]
    for n in (12,14,16,20,22,24,28,32,34,36,40):
        is_val=n in (14,22,34)
        rng=Random(882021+n)
        count=24 if is_val else 96 if n==24 else 48
        pairs=list(combinations(range(n),2))
        block={}
        for name,m in [('sparse',(4*n+1)//3),('dense',(55*n+12)//24)]:
            if name=='sparse' and not is_val and n not in (24,40):continue
            out=[];tries=0
            while len(out)<count:
                tries+=1
                c=random_formula(n,m,rng,pairs)
                f=Formula(n,c)
                if not f.possible():continue
                assert f.scc_ok()
                digest=str((n,c))
                if digest in reserved:continue
                reserved.add(digest)
                out.append(c)
            block[name]=out
            print(n,name,m,count,tries,flush=True)
            log.append([n,name,m,count,tries])
        panels[str(n)]=block
    Path('formulas.json').write_text(json.dumps(panels,separators=(',',':')))
    with open('draws.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('n density clauses formulas sampled'.split());w.writerows(log)

if __name__=='__main__':build()
