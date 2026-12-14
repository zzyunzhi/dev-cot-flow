"""Evaluation only. Four short attempts or one longer flow attempt with the same call count."""
from measure import *
from analysis import write,data
from statistics import mean
def main():
    out=[]
    for s in SEEDS:
        for a in ARCH:
            model=load('flow',a,s)
            for r in data('flow',a,s,'test'):
                n,d=r['n'],r['density']
                if n not in (24,40):continue
                e=torch.tensor([g[2] for g in panels(n,'test')[d]])
                key=810000000+1900000*s+30000*n+5000*int(d=='sparse')
                k=4*(n-1)
                solved=torch.cat([trial(model,'flow',e[lo:lo+48],n,k,key+lo) for lo in range(0,len(e),48)])
                out.append(dict(seed=s,variant=a,n=n,density=d,calls=k,graphs=len(e),four_short=int(r['pass4']),one_long=int(solved.sum()),one_long_counts=''.join(map(str,solved.long().tolist()))))
            print(s,a,[(r['four_short'],r['one_long']) for r in out[-4:]],flush=True)
    write(ROOT/'effort.csv',out)
if __name__=='__main__':main()
