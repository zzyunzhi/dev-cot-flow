"""Count locally forced steps on the two exact solutions along fixed-order prefixes."""
import random,csv
from statistics import mean
n=40
rng=random.Random(7712300+n)
orders=[('natural',list(range(n)))]+[('shuffled',[0]+rng.sample(list(range(1,n)),n-1)) for _ in range(48)]
out=[]
for k,(mode,p) in enumerate(orders):
    counts=[0]*3
    for j in range(1,n):
        i=p.index(j)
        seen={z%3 for z in range(n) if p[z]<j and 1<=abs(z-i)<=2}
        counts[len(seen)]+=1
    out.append([mode,max(k-1,0),*counts])
with open('chain-exposure.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['layout','index','three_options','two_options','forced']);w.writerows(out)
print('ordered',out[0],'shuffled',*[mean(x[i] for x in out[1:]) for i in (2,3,4)])
