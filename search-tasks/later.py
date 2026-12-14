"""Does a newly created forced move draw the selector even without touching the pin?"""
from unit import *
@torch.inference_mode()
def later(arm,s,n=40):
    data=F[str(n)]['dense']
    net=get(arm,s,2400)
    key=70000000+1900000*s+30000*n
    win,x,_,_,_=sample(net,'order',torch.tensor(data),n,key,False)
    times=torch.rand((len(data),n-1),generator=torch.Generator().manual_seed(key+300000000)).sort(-1).values
    # Pre-action states after 1, 4 and 8 commitments. Only vary a clause with a
    # non-pinned assigned endpoint and a blank endpoint. Both choices must remain
    # possible on removing this clause. Use the actual clock for the pre-action state.
    for j in (1,4,8):
        examples=[]
        for g,(c,state) in enumerate(zip(data,x[:,j].tolist())):
            known=sum(1<<(2*i+v) for i,v in enumerate(state) if v<2)
            f=Formula(n,c)
            if f.propagate(0,known)==-1:continue
            for p,(i,k,_,_) in enumerate(c):
                if i==0:continue
                if state[k]!=2:i,k=k,i
                if state[i]==2 or state[k]!=2:continue
                h=Formula(n,c[:p]+c[p+1:])
                if not all(h.propagate(0,known|(1<<(2*k+b)))!=-1 for b in (0,1)):continue
                # The source variable stays in the same ordered slot of the relation.
                cs=[]
                for active in (True,False):
                    for val in (0,1):
                        a=state[i] if active else 1-state[i]
                        q=[i,k,a,1-val] if i<k else [k,i,1-val,a]
                        variant=c[:p]+[q]+c[p+1:]
                        assert Formula(n,variant).forces(state)[k]==((1<<(1-val)) if active else 0)
                        cs.append(variant)
                examples.append((g,k,state,cs))
        for lo in range(0,len(examples),20):
            rows=examples[lo:lo+20]
            b=len(rows)
            e=torch.tensor([cs for _,_,_,variants in rows for cs in variants])
            board=torch.tensor([st for _,_,st,_ in rows]).repeat_interleave(4,0)
            t=times[torch.tensor([g for g,_,_,_ in rows]),j].repeat_interleave(4)
            d,z=net(inputs(e,n),board,t,board==2)
            d=d.exp().view(b,4,n)
            v=z.softmax(-1).view(b,4,n,2)
            for q,(g,k,_,_) in enumerate(rows):
                p=v[q,:,k,:]
                yield dict(arm=arm,seed=s,graph=g,step=j,variable=k,d_active=float(d[q,:2,k].mean()),d_inactive=float(d[q,2:,k].mean()),
                    right_active=float((p[0,0]+p[1,1])/2),right_inactive=float((p[2,0]+p[3,1])/2),
                    tracks_active=int(p[0,0]>.5 and p[1,1]>.5),tracks_inactive=int(p[2,0]>.5 and p[3,1]>.5))
if __name__=='__main__':
    rows=[]
    for arm in ('order-grpo','order-ac'):
        for s in SEEDS:rows.extend(later(arm,s))
        for j in (1,4,8,0):
            by=[[r for r in rows if (j==0 or r['step']==j) and r['arm']==arm and r['seed']==s] for s in SEEDS]
            print(arm,j,sum(map(len,by)),*[f"{k} {mean(mean(z[k] for z in b) for b in by):.2%}" for k in list(by[0][0])[5:]],flush=True)
    write(output/'unit-later.csv',rows)
