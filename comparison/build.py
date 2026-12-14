"""Rebuild the comparison figures from the saved evaluations.

Run with Python 3.10+ in this folder. No model inference or optimization.
All neural lines have equal weight per training seed. The band is the sample
standard deviation across the three seed estimates, clipped to [0, 1].
"""
import csv
import io
import math
import sys
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import mean, stdev
from xml.etree import ElementTree as ET
from zipfile import ZipFile

OUT = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv)>1 else OUT.parent
SEEDS = (11,23,47)
POL = ('fixed','order','refine')
COLOR = dict(fixed='#626b7e',order='#175c9e',refine='#b34818',long='#77499d',reference='#197653',
             grpo='#175c9e', ac='#b34818', plain='#626b7e',
             small='#175c9e',medium='#197653',large='#b34818')
NAME = dict(fixed='Fixed-order AR', order='Learned-order AR', refine='Parallel refinement',
            long='One longer refinement run', reference='Reference rule',
            grpo='GRPO', ac='Actor–critic', plain='GRPO, earlier initialization',
            small='12 vertices', medium='24 vertices', large='40 vertices')
stats = {}
def read(name):
    with (ROOT/name).open(newline='') as f:
        return list(csv.DictReader(f))

def summary(seq):
    if isinstance(seq, (float,int)):
        return (seq,seq,seq)
    assert len(seq)==3 and all(0 <= z <= 1 for z in seq),seq
    mu,sd=mean(seq),stdev(seq)
    return mu,max(0,mu-sd),min(1,mu+sd)

def chart(name,title,xs,data,*,ticks=None,axis=None,cap=1,wide=False,spacing='linear',measure='Mean success'):
    assert len(xs)>1 and all(len(row)==len(xs) for row in data.values())
    assert all(len(v)==3 for k,series in data.items() if k!='reference' for v in series)
    rows={k:[summary(v) for v in vs] for k,vs in data.items()}
    assert max(t[2] for series in rows.values() for t in series)<=cap+1e-10,(name,cap,rows)
    stats[name]=rows
    W,H = (400,154) if wide else (264,173)
    left,right,top,bottom=43,W-(23 if wide or name=='size-3sat' else 16),31,H-(44 if axis else 26)
    if ticks is None:ticks=xs
    if spacing=='even': xx=list(range(len(xs)))
    elif spacing=='log': xx=list(map(math.log2,xs))
    else:xx=xs
    x=[left+(u-xx[0])/(xx[-1]-xx[0])*(right-left) for u in xx]
    y=lambda p:bottom-p/cap*(bottom-top)
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Times New Roman,Times,serif" font-size="15" fill="#161e2e">',
         '<title>'+escape(title)+'</title>',
         '<desc>'+escape(measure)+', with a band of one sample standard deviation across training seeds. '+
         escape(' '.join(NAME[k]+' '+', '.join(str(col)+' '+f'{t[0]:.2%}' for col,t in zip(xs,series))+'.' for k,series in rows.items()))+'</desc>']
    put=out.append
    def text(x,y,label,anchor='middle',bold=False):
        put(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-weight="{"bold" if bold else "normal"}" fill="{"#161e2e" if bold else "#4b5971"}">{escape(str(label))}</text>')
    text(left,15,title,'start',True)
    for f in [0,.25,.50,.75,1]:
        u=y(cap*f)
        put(f'<path d="M{left} {u:.2f} H{right}" stroke="{"#bec8d8" if f==0 else "#e6eaf0"}"/>')
        if f in (0,.5,1):text(left-6,u+5,f'{f*cap*100:g}%','end')
    for a,b in zip(x,ticks):
        if b is not None:text(a,bottom+20,b)
    if axis:text((left+right)/2,H-3,axis)
    for k,series in rows.items():
        if k=='reference':continue
        edge=lambda i:[f'{u:.2f},{y(t[i]):.2f}' for u,t in zip(x,series)]
        shell=' '.join(edge(1)+edge(2)[::-1])
        put(f'<polygon points="{shell}" fill="{COLOR[k]}" fill-opacity="0.16"/>')
    for k,series in rows.items():
        c=COLOR[k]
        pts=' '.join(f'{u:.2f},{y(t[0]):.2f}' for u,t in zip(x,series))
        dash=' stroke-dasharray="5 3"' if k in ['long','reference'] else ''
        put(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2.15" stroke-linejoin="round"{dash}/>')
        for u,t in zip(x,series):
            put(f'<circle cx="{u:.2f}" cy="{y(t[0]):.2f}" r="2.6" fill="{c}"/>')
    svg='\n'.join(out+['</svg>'])
    ET.fromstring(svg)
    (OUT/(name+'.svg')).write_text(svg)

def arm(row):
    if 'arm' not in row:
        return ('refine' if row['policy']=='editor' else row['policy']),row['estimator']
    a=row['arm']
    if a in ('critic2','group2'):return 'refine',('grpo' if a=='group2' else 'ac')
    return tuple(a.split('-'))

def curves(xs,lookup,values=POL):
    return {k:[[float(lookup(k,x,s)) for s in SEEDS] for x in xs] for k in values}

# One final success per saved trajectory. Estimate the success of a set of k attempts
# by averaging over all sets of k distinct samples from the same instance.
def pass_at(draws,k):
    n,c=len(draws),sum(draws)
    assert 1<=k<=n
    return 1-math.comb(n-c,k)/math.comb(n,k)

def extra_budgets(*, counts=None):
    stored={(r['panel'],r['rule'],int(r['seed'])):r for r in read('search-tasks/results-by-seed.csv')}
    result={}
    with ZipFile(ROOT/'search-tasks/evidence.zip') as archive:
        for task in ['sat','sum','sudoku']:
            for pol in POL:
                rule='nar' if pol=='refine' else pol
                for seed in SEEDS:
                    hits=defaultdict(dict)
                    with archive.open(f'scores/{task}-{rule}-{seed}-2400.csv') as f:
                        for r in csv.DictReader(io.TextIOWrapper(f)):
                            if r['panel'] not in ('random-12','random-16','hidden-16','weights15-16','weights127-16'):continue
                            assert int(r['n'])==int(r['panel'].split('-')[-1])
                            d=hits[r['panel'],r['index']]
                            assert r['rep'] not in d
                            d[r['rep']]=int(r['solved'])
                    for panel in sorted({p for p,i in hits}):
                        samples=[list(a.values()) for (p,i),a in hits.items() if p==panel]
                        ref=stored[panel,rule,seed]
                        assert len(samples)==int(ref['instances']) and all(len(v)==4 for v in samples)
                        for k in (1,2,4):
                            result[panel,pol,seed,k]=mean(pass_at(g,k) for g in samples)
                        assert abs(result[panel,pol,seed,1]-float(ref['success']))<1e-9
                        assert result[panel,pol,seed,4]==mean(max(g) for g in samples)
                        if counts is not None and task=='sat':
                            # Within a model and a formula the four attempts are repeated
                            # observations. Compute frequencies over formulas within each seed.
                            assert len(samples)==128 and all(set(g)<={0,1} for g in samples)
                            values=[sum(g) for g in samples]
                            freq=[values.count(j)/len(values) for j in range(5)]
                            assert sum(freq)==1 and 1-freq[0]==result[panel,pol,seed,4]
                            assert sum(j*f for j,f in enumerate(freq))/4==result[panel,pol,seed,1]
                            counts[panel,pol,seed]=freq
    return result

domain={'color':'Coloring','sat':'2-SAT','3sat':'3-SAT','sum':'Subset Sum','sudoku':'Sudoku'}
def budgets():
    lookup={(r['domain'],int(r['n']),r['training'],r['strategy'],int(r['multiplier']),int(r['seed'])):float(r['success'])
           for r in read('matched-nfe/by-seed.csv')}
    for d in ['color','sat']:
        for n in (24,40):
            for train in ['grpo','ac']:
                xs=[(n-1)*k for k in (1,2,4,8)]
                dat=curves(xs,lambda p,x,s:lookup[d,n,train,p,x//(n-1),s],(*POL,'long'))
                assert dat['refine'][0]==dat['long'][0]
                title=domain[d]+' · '+str(n)+(' · actor–critic' if train=='ac' else (' · GRPO' if n==24 else ''))
                chart(f'calls-{d}-{n}-{train}',title,xs,dat,spacing='log',wide=(n==24 or train=='ac'))
    counts={}
    add=extra_budgets(counts=counts)
    for n in (12,16):
        xs=list(range(5))
        dat=curves(xs,lambda p,j,s:counts[f'random-{n}',p,s][j])
        chart(f'repeats-3sat-{n}',f'3-SAT · {n} variables',xs,dat,wide=True,cap=.8,
              axis='Successes in four attempts',measure='Share of formulas by exact number of successes')
    for panel,name,title,cap in [('random-16','3sat','3-SAT · 16',1),('hidden-16','sudoku','Sudoku · 16 blanks',1),
                              ('weights15-16','sum','Subset Sum · 1–15',.5),('weights127-16','wide','Subset Sum · 1–127',.06)]:
        xs=[16,32,64]
        dat=curves(xs,lambda p,x,s:add[panel,p,s,x//16])
        chart('calls-'+name,title,xs,dat,spacing='log',cap=cap)

def learning():
    steps=list(range(400,2401,400))
    curves_by_key={}
    for d in ['color','sat']:
        for r in read(f'construction-refinement/{d}-learning.csv'):
            pol,method=arm(r)
            for key,value in [('train','train_rate'),('eval','dense24'),('val','validation')]:
                curves_by_key[d,method,pol,int(r['seed']),int(r['batch']),key]=float(r[value])
    for r in read('search-tasks/curves.csv'):
        d='3sat' if r['task']=='sat' else r['task']
        pol='refine' if r['rule']=='nar' else r['rule']
        for key,value in [('train','training'),('eval','heldout')]:
            curves_by_key[d,'grpo',pol,int(r['seed']),int(r['batch']),key]=float(r[value])
    for d,panel in [('color','24 vertices'),('sat','24 variables'),('3sat','12 variables'),('sudoku','12 blanks'),('sum','16 items')]:
        for method in ['grpo','ac'] if d in ('color','sat') else ['grpo']:
            for key in (['train','eval','val'] if d in ('color','sat') else ['train','eval']):
                data=curves(steps,lambda p,x,s:curves_by_key[d,method,p,s,x,key])
                title=domain[d]+' · '+dict(train='training',eval='held out, '+panel,val='validation')[key]
                if key=='val':title+=' · '+('GRPO' if method=='grpo' else 'actor–critic')
                chart(f'learn-{d}-{method}-{key}',title,steps,data,wide=True,
                      ticks=[f'{x:,}' for x in steps],cap=.16 if d=='sum' else 1)

def transfer():
    dense=[12,16,20,24,28,32,36,40]
    for d in ['color','sat']:
        table=read('construction-refinement/sat-success-by-seed.csv' if d=='sat' else 'search-behavior/performance-by-seed.csv')
        idx={(*arm(r),int(r['seed'])):r for r in table}
        for train in ['grpo','ac']:
            for split in ['dense','sparse']+(['set2_dense','set2_sparse'] if d=='color' else []):
                xs=dense if split=='dense' else [24,40]
                dat=curves(xs,lambda p,x,s:idx[p,train,s][split+str(x)])
                title=domain[d]+' · '+{'dense':'dense','sparse':'sparse','set2_dense':'dense, set 2','set2_sparse':'sparse, set 2'}[split]
                if train=='ac' and split!='dense':title+=' · actor–critic'
                chart(f'size-{d}-{train}-{split}',title,xs,dat,ticks=[12,None,20,None,28,None,None,40] if len(xs)>2 else xs,
                      axis='Vertices' if d=='color' else 'Variables',wide=(split!='dense' or train=='ac'))
    extra={(r['panel'],r['rule'],int(r['seed'])):float(r['success']) for r in read('search-tasks/results-by-seed.csv')}
    ctl={r['panel']:r for r in read('search-tasks/results.csv')}
    for domain_key in ('3sat','sudoku','sum','wide'):
        if domain_key=='3sat':
            xs=[12,16,20,50];ticks=['12','16','UF20','UF50']
            keys=['random-12','random-16','uf20-91','uf50-218']
            title='3-SAT';axis='Test set by variable count';cap=1
        elif domain_key=='sudoku':
            xs=[4,8,12,16,24,32,40,48,54];ticks=[4,None,12,None,24,32,40,None,54]
            keys=[f'hidden-{x}' for x in xs]
            title='Sudoku';axis='Blank cells';cap=1
        else:
            m=15 if domain_key=='sum' else 127
            xs=[8,16,20,24,32,40];ticks=[8,16,None,24,32,40]
            keys=[f'weights{m}-{x}' for x in xs]
            title=f'Subset Sum · 1–{m}';axis='Items';cap=.16 if m==15 else .04
        dat=curves(xs,lambda p,x,s:extra[keys[xs.index(x)],'nar' if p=='refine' else p,s])
        dat['reference']=[float(ctl[q]['uniform' if domain_key in ('sum','wide') else 'heuristic']) for q in keys]
        chart('size-'+domain_key,title,xs,dat,ticks=ticks,axis=axis,cap=cap,spacing='even' if domain_key=='3sat' else 'linear')

def auxiliary():
    ds=read('plain-coloring/seeds.csv')
    def policy(p):
        return 'refine' if p=='flow' else p
    short={(r['split'],r['density'],policy(r['policy']),int(r['n']),int(r['seed'])):r
           for r in ds if r['split'] in ('test','new') and int(r['calls'])==int(r['n'])-1}
    for dataset,label in [('test','first'),('new','second')]:
        for density in ['dense','sparse']:
            name={('test','dense'):'initial', ('test','sparse'):'initial-sparse',
                  ('new','dense'):'initial-new-dense',('new','sparse'):'initial-new-sparse'}[dataset,density]
            xs=list(range(12,41,4)) if name=='initial' else [24,40]
            data=curves(xs,lambda p,n,s:short[dataset,density,p,n,s]['pass1'])
            chart(name,f'{density.title()} · {label} set',xs,data,wide=True,axis='Vertices')
    # The effort file records counts of solved graphs, separately for each seed.
    effort={(r['density'],int(r['n']),int(r['seed'])):r for r in read('plain-coloring/effort.csv')
            if r['variant']=='base'}
    for density in ['dense','sparse']:
        xs=[24,40]
        data=curves(xs,lambda p,n,s:short['test',density,p,n,s]['pass4'])
        data['long']=[]
        for j,n in enumerate(xs):
            run=[effort[density,n,s] for s in SEEDS]
            assert all(int(r['calls'])==4*(n-1) for r in run)
            assert data['refine'][j]==[int(r['four_short'])/int(r['graphs']) for r in run]
            data['long'].append([int(r['one_long'])/int(r['graphs']) for r in run])
        chart('initial-four-'+density,density.title()+' · first set',xs,data,wide=True,axis='Vertices')
    out={}
    for r in read('search-behavior/editor-budgets-by-seed.csv'):
        out[r['estimator'],int(r['seed']),int(r['n']),int(r['calls'])]=float(r['success'])
    for r in ds:
        if r['split']=='heat':out['plain',int(r['seed']),int(r['n']),int(r['calls'])]=float(r['pass1'])
    xs=[5,10,20,40,80,160,320]
    for n in range(12,41,4):
        data=curves(xs,lambda method,x,s:out[method,s,n,x],('grpo','ac','plain'))
        chart(f'length-n{n}',f'{n} vertices',xs,data,axis='Calls in one attempt',spacing='log',wide=True)
    # Compact views by method for the linked source material.
    for key in ['grpo','ac','plain']:
        xs=[5,10,20,40,80,160,320]
        sizes=dict(small=12,medium=24,large=40)
        data=curves(xs,lambda p,x,s:out[key,s,sizes[p],x],sizes)
        chart('length-'+key,{'grpo':'GRPO','ac':'Actor–critic','plain':'Original initialization'}[key],xs,data,axis='Calls in one attempt',spacing='log',wide=True)
if __name__=='__main__':
    budgets();learning();transfer();auxiliary()
    print(len(stats),'verified panels')
    for name,rows in stats.items():
        if name.startswith(('calls-','size-')):print(name,'  '.join(f'{k} {v[-1][0]:.1%}' for k,v in rows.items()))
