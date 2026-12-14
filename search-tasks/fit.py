from net import *
import csv,sys,os,time
def update(net,batch,n,key,opt,verify=False):
    r,t,data=play(net,batch,n,key,DRAWS,True)
    mixed=int(((r.sum(1)>0)&(r.sum(1)<DRAWS)).sum())
    b,n=t.shape
    adv=((r-r.mean(1,keepdim=True))/r.std(1,correction=0,keepdim=True).clamp_min(1e-8)).reshape(b,1)
    chosen=adv[:,0]!=0 if net.rule=='nar' else torch.ones(b,dtype=torch.bool)
    if not chosen.any():return int(r.sum()),mixed,0.,0.
    sub=tuple(a.repeat_interleave(DRAWS,0)[chosen].repeat_interleave(n,0) for a in batch)
    states,*moves,old=[z[chosen] for z in data]
    x=states.flatten(0,1)
    time=t[chosen].flatten()
    adv=adv[chosen]
    for epoch in range(2):
        site,z=net(sub,x,time)
        if net.rule=='nar':
            y=moves[0].flatten(0,1)
            if verify:assert (z.exp().sum(-1)-1).abs().max()<1e-4
            score=z.gather(2,y.unsqueeze(2)).squeeze(-1).sum(1)
            bonus=0.
        else:
            v,y=[a.flatten() for a in moves]
            ii=torch.arange(len(v))
            lp=z[ii,v].log_softmax(-1)
            score=lp[ii,y]
            if site is not None:score=score+site[ii,v]
            bonus=.06*(lp*lp.exp()).sum(-1).mean()
        score=score.view_as(old)
        if epoch==0:
            err=float((score.detach()-old).abs().max())
            assert err<.01,err
        ratio=(score-old).exp()
        loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).sum()/(b*n)+bonus
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return int(r.sum()),mixed,err,float(norm)
def setup(task,rule,seed):
    net=Model(task,rule,seed)
    biases=[layer.bias for layer in net.layers]
    other=[p for p in net.parameters() if not any(p is b for b in biases)]
    opt=torch.optim.Adam([dict(params=other,lr=.00065),dict(params=biases,lr=.012)])
    return net,opt
def run(task,rule,seed,smoke=False):
    net,opt=setup(task,rule,seed)
    start=time.monotonic()
    base=Path('runs')/f'{task}-{rule}-{seed}'
    if not smoke:
        f=open(str(base)+'.csv','x',newline='')
        w=csv.writer(f)
        w.writerow(['batch','n','digest','wins','mixed','rescore','norm','elapsed'])
        def save(j):
            p=Path(f'{base}-{j}.pt')
            torch.save(dict(task=task,rule=rule,seed=seed,batch=j,actor=net.state_dict()),p.with_suffix('.tmp'))
            p.with_suffix('.tmp').replace(p)
        save(0)
    for j,n,raw,key in stream(task,seed):
        e=prepare(task,n,raw)
        wins,mixed,err,norm=update(net,e,n,key,opt,smoke)
        if smoke and j>=12:
            print(task,rule,round((time.monotonic()-start)/j,4),sum(p.numel() for p in net.parameters()),flush=True)
            return
        if not smoke:
            w.writerow([j,n,digest(raw),wins,mixed,err,norm,round(time.monotonic()-start,2)])
            if j%50==0 or j==1:f.flush()
            if j%400==0:
                save(j)
                print(task,rule,seed,j,round(time.monotonic()-start,1),flush=True)
    if not smoke:f.close()
if __name__=='__main__':
    if len(sys.argv)==1:
        for t in TASKS:
            for a in RULES:run(t,a,11,True)
    else:run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
