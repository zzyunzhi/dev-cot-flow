"""Paired inference, with all graph diagnostics performed offline."""
import torch,sys,csv,json
from pathlib import Path
from actors import load,rollout
from train import inputs,check,draw,get,RUN,SEEDS
from bridge import schedule
DATA=json.loads(Path('fresh.json').read_text())
def panel(tag,lo,seed):
    e=torch.tensor([z[2] for z in DATA[tag][lo:lo+8]]).repeat_interleave(16,0)
    key=632000+seed*3010+lo*31+len(e[0])*1000000
    return e,inputs(e,24),key
def counts(g,y,tag,mode,rule,seed,graph):
    ids=y.reshape(-1,4,24)
    n=sum(float(len(rows.unique(dim=0))) for rows in ids)
    return [seed,tag,mode,rule,graph,len(g),int(g.sum()),int(g.view(-1,4).any(1).sum()),n]
HEAD='seed panel model rule graph trials wins pass4 distinct'.split()
def H(lp):return -(lp.exp()*lp).sum(-1)
@torch.inference_mode()
def run_ar(seed):
    plain=get(seed,'bridge_ar');ent=get(seed,'bridge_entropy')
    with open(RUN/f'perf-fixed-{seed}.csv','w') as f:
        w=csv.writer(f);w.writerow(HEAD+['entropy'])
        for tag in ('dense','sparse'):
            boards=[]
            for lo in range(0,96,8):
                e,a,key=panel(tag,lo,seed);b=len(e)
                gen=torch.Generator().manual_seed(key)
                start=torch.randint(3,(b,24),generator=gen);start[:,0]=0;start[:,1:]=3
                eps=torch.rand(23,b,23,generator=gen)
                ts=schedule('random',b,23,key)
                for rule in ['plain','bonus']:
                    x=start.clone()
                    entropies=[]
                    for j in range(23):
                        net=ent if rule=='bonus' else plain
                        z=net(a,x,ts[:,j],vertex=j+1)[:,0]
                        lp=z.log_softmax(-1)
                        entropies.append(H(lp))
                        x[:,j+1]=draw(lp,eps[j,:,j])
                    if rule=='bonus' and tag=='dense':boards.append(x)
                    oks=check(x,e).view(8,16)
                    eh=torch.stack(entropies).view(23,8,16).mean((0,2))
                    for q,g in enumerate(oks):
                        w.writerow(counts(g,x.view(8,16,24)[q],tag,'fixed',rule,seed,lo+q)+[float(eh[q])])
                f.flush()
            if boards:
                x=torch.cat(boards)
                torch.save((x,torch.arange(1,24).expand(len(x),-1)),RUN/f'path-fixed-{seed}.pt')
            print('fixed',seed,tag,flush=True)

@torch.inference_mode()
def run_choose(seed,mode):
    logits_mode={'cap':'revise','release':'once'}.get(mode,mode)
    behavior={'cap':'once','release':'revise'}.get(mode,mode)
    net=load(seed,logits_mode)
    with open(RUN/f'perf-{mode}-{seed}.csv','w') as f:
        w=csv.writer(f);w.writerow(HEAD+['visits','changes','blocked'])
        for tag in ('dense','sparse'):
            boards={}
            for lo in range(0,96,8):
                e,a,key=panel(tag,lo,seed)
                for rule in (['learned','fixed','uniform'] if mode=='order' else ['learned']):
                    (states,allowed,v,y,logp),ts,r,x=rollout(net,behavior,a,e,key,group=1,how=rule)
                    if mode=='order' and tag=='dense':boards.setdefault(rule,[]).append(torch.cat([x,v],1))
                    used=torch.zeros_like(x,dtype=torch.bool);used.scatter_(1,v,True)
                    visits=used.sum(1)
                    changes=(states.gather(2,v[:,:,None]).squeeze(-1)!=y).sum(1)
                    u0,u1=e.unbind(-1)
                    start=states[:,0]
                    blocked=((start.gather(1,u0)==start.gather(1,u1))&~used.gather(1,u0)&~used.gather(1,u1)).any(1)
                    assert not (r.flatten().bool()&blocked).any()
                    assert torch.equal(check(x,e),r.flatten().bool())
                    if behavior!='revise':assert (visits==23).all()
                    for q,g in enumerate(r.view(8,16)):
                        w.writerow(counts(g,x.view(8,16,24)[q],tag,mode,rule,seed,lo+q)+[int(z.view(8,16)[q].sum()) for z in (visits,changes,blocked)])
                f.flush()
            for rule,parts in boards.items():
                p=torch.cat(parts);torch.save((p[:,:24],p[:,24:]),RUN/f'path-{mode}-{rule}-{seed}.pt')
            print(mode,seed,tag,flush=True)
if __name__=='__main__':
    seed=int(sys.argv[2]);mode=sys.argv[1]
    if mode=='fixed':run_ar(seed)
    else:run_choose(seed,mode)
