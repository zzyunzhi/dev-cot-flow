"""Control the training clock and inference clock separately. No intermediate validation is used."""
import sys,csv,json,torch
from pathlib import Path
from bridge import schedule
from deadline import clock
from train import inputs,action_logp,draw,get,check
DATA=json.loads(Path('fresh.json').read_text())
def panel(tag,lo,seed,d=16):
    e=torch.tensor([z[2] for z in DATA[tag][lo:lo+8]]).repeat_interleave(d,0)
    a=inputs(e,24)
    key=632000+seed*3010+lo*31+len(e[0])*1000000
    return e,a,key

def times(b,k,key,rule):
    if rule=='deadline':return clock(b,k,key)
    if rule=='zero':ts=torch.zeros(b,k)
    elif rule=='reverse':ts=schedule('random',b,k,key).flip(1)
    else:ts=schedule('random' if rule=='bridge' else rule,b,k,key)
    return torch.full((b,),k),ts

@torch.inference_mode()
def simulate(net,mode,rule,e,a,key,k=23):
    b=len(e);n=a.shape[-1]
    count,ts=times(b,k,key,rule)
    isflow=mode=='flow'
    calls=count if isflow else count.clamp_max(n-1)
    gen=torch.Generator().manual_seed(key)
    x=torch.randint(3,(b,n),generator=gen);x[:,0]=0
    if not isflow:x[:,1:]=3
    u=torch.rand(int(calls.max()),b,n-1,generator=gen)
    for j,eps in enumerate(u):
        ix=(calls>j).nonzero().flatten() if rule=='deadline' else slice(None)
        lp=action_logp(net,a[ix],x[ix],ts[ix,j],mode,j,.2)
        if isflow:x[ix,1:]=draw(lp,eps[ix])
        else:x[ix,j+1]=draw(lp,eps[ix,j:j+1])[:,0]
    done=(x!=3).all(1)
    if not isflow:assert torch.equal(done,count>=n-1)
    assert (x[:,0]==0).all() and (calls<=count).all()
    ok=done&check(x,e)
    return x,torch.stack([ok,done,calls,count],1)

def run(seed,train,mode):
    model=get(seed,train+'_'+mode)
    rules={'bridge':['bridge','mean'],'deadline':['deadline','bridge'],'mean':['mean']}[train]
    with open(f'runs/test-{train}-{mode}-{seed}.csv','w') as f:
        w=csv.writer(f)
        w.writerow('seed tag train mode test graph trials calls rings complete wins pass2 pass4 pass8'.split())
        for tag in ['dense','sparse']:
            boards=[]
            for lo in range(0,96,8):
                e,a,key=panel(tag,lo,seed)
                for rule in rules:
                    x,stats=simulate(model,mode,rule,e,a,key)
                    if rule==train and tag=='dense' and mode!='flow':boards.append(x)
                    for q,g in enumerate(stats.view(8,16,4)):
                        ok,complete,calls,rings=g.sum(0).tolist()
                        multi=[int(g[:,0].reshape(-1,r).any(1).sum()) for r in (2,4,8)]
                        w.writerow([seed,tag,train,mode,rule,lo+q,16,calls,rings,complete,ok,*multi])
                f.flush()
            if boards:
                torch.save(torch.cat(boards).view(96,16,24),f'runs/states-{train}-{mode}-{seed}.pt')
            print(train,mode,seed,tag,flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2],sys.argv[3])
