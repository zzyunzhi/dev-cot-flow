"""Extrapolate to 40 vertices. Condition the separate Poisson model on a fixed count for a compute-matched control."""
from event import *
@torch.inference_mode()
def extra(seed):
    records=[]
    nets={m:get(seed,m) for m in (*MODES,'event')}
    sets=json.loads((ROOT/'beyond.json').read_text())
    for tag in ('six','eight','twelve','sparse','dense'):
        sets[tag]=data()[tag]
    for tag,items in sets.items():
        n=items[0][1];t=n-1
        for i in range(0,len(items),8):
            chunk=items[i:i+8];b=len(chunk)
            e=torch.tensor([s[2] for s in chunk]);a=inputs(e,n)
            rng=469032+seed*3000+i*41+n
            def write(mode,rule,r,cost,cycles):
                for j,row in enumerate(r.view(b,-1)):
                    records.append([seed,mode,2400,tag,chunk[j][0],i+j,rule,cost,cycles,len(row),int(row.sum())])
            if n>24:
                draws=8
                aa=a.repeat_interleave(draws,0);ee=e.repeat_interleave(draws,0)
                for mode,rule,scale in [('ar','unit',1.),('entropy','unit',1.),('flow','unit',1.),('flow','scaled',t/5)]:
                    r=sample(nets[mode],mode,aa,ee,1,torch.Generator().manual_seed(rng),scale)[3]
                    write(mode,rule,r,t,1)
                r=events(nets['event'],aa,ee,1,torch.Generator().manual_seed(rng))[1]
                write('event','poisson',r,'expected 39',1)
            for cycles in ([1,4] if n==24 else [1]):
                rep=({'six':16,'eight':12,'twelve':12}.get(tag,8))//cycles
                aa=a.repeat_interleave(rep,0);ee=e.repeat_interleave(rep,0)
                gen=torch.Generator().manual_seed(rng+(77182 if cycles==4 else 0))
                boards=None;hits=[]
                for j in range(cycles):
                    _,r,boards,c=events(nets['event'],aa,ee,1,gen,boards,fixed=True)
                    assert torch.all(c==t)
                    hits.append(r)
                write('event','fixed' if cycles==1 else 'fixed-continue4',torch.stack(hits).any(0),cycles*t,cycles)
                if cycles==1 and n==24:write('event','fixed-iid4',r.view(-1,4).any(1),4*t,4)
    with open(RUN/f'extra-{seed}.csv','w') as f:
        w=csv.writer(f);w.writerow(['seed','mode','step','tag','key','index','rule','boards','verifier','draws','wins']);w.writerows(records)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as w:list(w.map(extra,SEEDS))
