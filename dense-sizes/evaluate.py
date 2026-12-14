"""Paired learning curves, size transfer, and clock comparison. Run from this directory."""
from train import Net,check,inputs,RUN,draw,jump_logp
from learned_deadline import select
from actors import Choose
from compare import times
from pathlib import Path
import torch,sys,time,json,csv,os

marks=[0,100,200,400,600,900,1200,1600,2000,2400,3000,3600,4200,4800]
models={'fixed':'bridge_entropy','flow':'bridge_flow','order':'order','det':'mean','pois':'deadline','scratch':'scratch'}
def model(m,s,j):
    p=RUN/f'{models[m]}-{s}-{j}.pt'
    if m=='scratch':
        from scratch import Draft
        net=Draft()
    elif m in ('fixed','flow'):net=Net()
    else:net=Choose()
    for _ in range(900):
        if p.exists():break
        time.sleep(1)
    net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
    return net.eval()

@torch.inference_mode()
def test(net,m,s,step,rule,n=24,trials=16,hide=False):
    filename=RUN/f'eval-{m}-{s}-{step}-{rule}-{n}{"-hidden" if hide else ""}.csv'
    if filename.exists():return
    data=json.loads(Path('fresh.json' if n==24 else 'forty.json' if n==40 else f'panel-{n}.json').read_text())
    k=n-1
    is_order=m in ('order','det','pois')
    is_scratch=m=='scratch'
    with open(str(filename)+'.tmp','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('policy seed batch clock n panel graph trials calls complete wins pass2 pass4 pass8 forced_chosen opportunities'.split())
        for tag,cases in data.items():
            for lo in range(0,len(cases),8):
                e=torch.tensor([z[2] for z in cases[lo:lo+8]]).repeat_interleave(trials,0)
                a=inputs(e,n)
                key=632000+s*3010+lo*31+len(e[0])*1000000
                b=len(e);ix=torch.arange(b)
                count,t=times(b,k*(1+int(is_scratch)),key,rule)
                calls=count.clamp_max(k) if m!='flow' and not is_scratch else count
                g=torch.Generator().manual_seed(key)
                x=torch.randint(3,(b,n),generator=g);x[:,0]=0
                if m!='flow':x[:,1:]=3
                noise=torch.rand(int(calls.max()),b,k,generator=g)
                v=torch.rand(int(calls.max()),b,generator=torch.Generator().manual_seed(key+500000000))
                if is_scratch:draft=torch.full_like(x,3)
                chosen=torch.zeros(b,dtype=torch.long);opp=chosen.clone();actual=chosen.clone()
                for j in range(len(noise)):
                    idx=ix[calls>j] if rule=='deadline' else ix
                    actual[idx]+=1
                    if is_order:
                        allowed=x[idx]==3
                        site,z=net(a[idx],x[idx],t[idx,j],allowed)
                        ids=select(site,v[j,idx])
                        ar=torch.arange(len(idx))
                        assert allowed[ar,ids].all()
                        lp=z[ar,ids].log_softmax(-1)
                        if j<4:
                            cols=(x[idx,:,None]==torch.arange(3)).float()
                            sat=(((a[idx]==1).float()@cols)>0).sum(2)
                            forced=(sat==2)&allowed
                            mixed=forced.any(1)&(allowed&~forced).any(1)
                            opp[idx]+=mixed.long()
                            chosen[idx]+=(mixed&forced[ar,ids]).long()
                        x[idx,ids]=draw(lp,noise[j,idx,ids-1])
                    elif m=='flow':
                        z=net(a[idx],x[idx],t[idx,j])[:,1:]
                        x[idx,1:]=draw(jump_logp(z,x[idx,1:],.2),noise[j,idx])
                    elif is_scratch:
                        i=j%k+1
                        second=j>=k
                        seen=torch.full_like(draft,3) if hide and second else draft
                        z=net(a,x,t[:,j],seen,torch.full((b,),int(second)),i)[:,0]
                        y=draw(z.log_softmax(-1),noise[j,:,i-1])
                        if second:x[:,i]=y
                        else:draft[:,i]=y
                    else:
                        z=net(a[idx],x[idx],t[idx,j],vertex=j+1)[:,0]
                        x[idx,j+1]=draw(z.log_softmax(-1),noise[j,idx,j])
                assert torch.equal(actual,calls)
                done=(x<3).all(1)
                assert (x[:,0]==0).all() and (done.all() if m=="flow" else torch.equal(done,count>=k))
                success=done&check(x,e)
                pack=torch.stack([calls,done,success,chosen,opp],1)
                for q,z in enumerate(pack.view(8,trials,5)):
                    num,fin,ok,nc,na=z.sum(0).tolist()
                    multiple=[int(z[:,2].reshape(-1,r).any(1).sum()) for r in (2,4,8)]
                    w.writerow([m+('_hidden' if hide else ''),s,step,rule,n,tag,lo+q,trials,num,fin,ok,*multiple,nc,na])
    os.replace(str(filename)+'.tmp',filename)

def run(m,s):
    start=time.perf_counter()
    steps=([2400] if m in ('det','pois') else [1200,2400] if m=='scratch' else [2400,4800]+[j for j in marks if j not in (2400,4800)])
    for step in steps:
        net=model(m,s,step)
        rules={'order':['bridge','mean'],'det':['mean','bridge'],'pois':['deadline','bridge']}.get(m,['bridge']) if step==2400 else ['bridge']
        for rule in rules:test(net,m,s,step,rule)
        if m in ('fixed','order','flow') and step==2400:test(net,m,s,step,'bridge',40)
        if m=='scratch':test(net,m,s,step,'bridge',hide=True)
        print(m,s,step,round(time.perf_counter()-start,2),flush=True)

if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
