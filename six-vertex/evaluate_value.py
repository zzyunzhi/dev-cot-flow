"""Exact small-state tests of Q^pi. Paired solution budgets on previously held-out graphs."""
from action_value import *
from diagnostics import answers,save
from evaluate import dataset

@torch.inference_mode()
def exact(actor,models,seed,tag):
    keys,n,es=dataset(tag)
    result=[]
    for g,(key,e) in enumerate(zip(keys,es)):
        sol=torch.tensor(answers(tag,g))
        k=len(sol)
        a=inputs(e[None],n)
        s=torch.where(torch.arange(n)[None,None,:]<=torch.arange(n-1)[None,:,None],sol[:,None,:],3)
        flat=s.flatten(0,1)
        logits=[]
        for j in range(0,len(flat),192):
            v=flat[j:j+192]
            idx=torch.arange(j,j+len(v))%(n-1)
            z=actor(a.expand(len(v),n,n),v,idx/(n-1))
            logits.append(z[torch.arange(len(v)),idx+1])
        z=torch.cat(logits).view(k,n-1,3)
        logp=z.double().log_softmax(-1)
        chain=logp.gather(2,sol[:,1:,None]).squeeze(-1)
        base=chain.sum(1).logsumexp(0).exp().item()
        for depth in range(n-1):
            _,ix,group=np.unique(sol[:,:depth+1].numpy(),axis=0,return_index=True,return_inverse=True)
            m=len(ix)
            states=s[ix,depth]
            lq=np.full((m,3),-np.inf)
            np.logaddexp.at(lq,(group,sol[:,depth+1].numpy()),chain[:,depth+1:].sum(1).numpy())
            target=torch.from_numpy(lq)
            q=target.exp()
            lp=logp[ix,depth]
            assert q.max()<=1.00005
            estimate=((lp+target).logsumexp(1)+chain[ix,:depth].sum(1)).logsumexp(0).exp().item()
            assert abs(base-estimate)<1e-7
            # Neither the exact log values nor feasibility are available to any sampler.
            preds={mode:net(a.expand(m,n,n),states,torch.full((m,),depth+1)) for mode,net in models.items()}
            viable=target.isfinite()
            seen=torch.zeros(m,3,dtype=torch.bool)
            for u,v in e.tolist():
                if v==depth+1 and u<=depth:
                    seen[torch.arange(m),states[:,u]]=True
            assert not (viable&seen).any()
            critical=(~seen&~viable).any(1)
            for mode,est in [('actor',lp),*preds.items()]:
                choice=est.argmax(1)
                keep=viable[torch.arange(m),choice]
                opt=target[torch.arange(m),choice]==target.amax(1)
                regret=q.amax(1)-q[torch.arange(m),choice]
                # Exact loss of the first guided decision followed by the original actor.
                guided=(lp+est).softmax(1) if mode!='actor' else lp.exp()
                gain=(q*(guided-lp.exp())).sum(1)
                rmse=(q-est.exp()).square().mean() if mode!='actor' else ''
                mae=((est[viable]-target[viable]).abs()/(n-1-depth)).mean() if mode!='actor' else ''
                result.append([seed,tag,key,depth,n-1-depth,mode,m,base,q.mean().item(),
                    float(opt.double().mean()),float(keep.double().mean()),int(critical.sum()),
                    int(keep[critical].sum()),float(regret.mean()),float(gain.mean()),
                    float(rmse) if mode!='actor' else '',float(mae) if mode!='actor' else ''])
    return result

@torch.inference_mode()
def solve(actor,models,seed,tag):
    items=(json.loads((ROOT/'beyond.json').read_text())[tag] if '40' in tag else data()[tag])
    n=items[0][1]
    records=[]
    for i in range(0,len(items),4):
        part=items[i:i+4]
        b=len(part)
        base=torch.tensor([g[2] for g in part])
        gen=torch.Generator().manual_seed(271924+6000*seed+71*i+n)
        noise=torch.rand(n-1,b,16,generator=gen)
        for mode,model in [('actor',None),*models.items()]:
            samples=16 if model is None else 8
            e=base.repeat_interleave(samples,0)
            a=inputs(e,n)
            x=torch.full((b*samples,n),3)
            x[:,0]=0
            for j in range(1,n):
                z=actor(a,x,torch.tensor([(j-1)/(n-1)]))[:,j]
                if model is not None:
                    z=z.double()+model(a,x,torch.full((len(e),),j))
                u=noise[j-1] if model is None else noise[j-1,:,::2]
                x[:,j]=draw(z.log_softmax(-1),u.flatten())
            r=check(x,e).view(b,samples)
            assert torch.all(x[:,0]==0)
            for j,graph in enumerate(part):
                for k in [1,2,4]:
                    if model is not None and k==4:
                        continue
                    good=r[j].reshape(-1,k).any(1)
                    cost=k*(n-1)*(1 if model is None else 2)
                    records.append([seed,tag,graph[0],mode,cost,k,len(good),int(good.sum())])
    return records

def evaluate_seed(seed):
    actor=get(seed,'entropy')
    models={s:loadq(seed,s,actor) for s in ['six','mixed']}
    val=[]
    for tag in ['six','eight','dense']:
        val.extend(exact(actor,models,seed,tag))
    save(f'qtest-{seed}.csv',
         'seed tag graph depth remaining mode parents exact_solve mean_target best_action viable critical critical_viable regret gain mse log_error',val)
    print(seed,'values',flush=True)
    records=[]
    for tag in ['six','eight','sparse','dense','sparse40','dense40']:
        records.extend(solve(actor,models,seed,tag))
    save(f'guided-{seed}.csv','seed tag graph mode calls checks trials wins',records)
    print(seed,'scores',flush=True)

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(evaluate_seed,SEEDS))
