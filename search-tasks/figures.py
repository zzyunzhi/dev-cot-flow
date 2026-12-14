"""Report averages of per-seed rates, spanning the full seed range."""
from xml.etree import ElementTree
from pathlib import Path
from summary import *
colors={'fixed':'#6b7081','order':'#195b9d','nar':'#b14314','control':'#247256'}
names=['Fixed-order AR','Learned-order AR','Parallel refinement','Reference rule']
def start(h,title,desc):
    global body
    body=[f'<svg xmlns="http://www.w3.org/2000/svg" width="820" height="{h}" viewBox="0 0 820 {h}" font-size="15" font-family="Times New Roman,Times,serif" fill="#19243b">',f'<title>{title}</title>',f'<desc>{desc}</desc>',f'<rect width="820" height="{h}" fill="#fff"/>']
def finish(p):
    svg='\n'.join(body+['</svg>'])
    ElementTree.fromstring(svg)
    Path(p).write_text(svg)
def label(x,y,msg,anchor='start',bold=False):
    body.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{"bold" if bold else "normal"}">{msg}</text>')
def line(x,X,y,Y,c,w=1,dash='none'):
    body.append(f'<path d="M{x} {y} L{X} {Y}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
def legend(ctl=True):
    for pos,color,title in zip([74,238,426,600] if ctl else [125,312,522],colors,names):
        line(pos,pos+23,16,16,colors[color],2.5,'5,3' if color=='control' else 'none')
        label(pos+29,21,title)
def axis(left,top,width,height,cap,xs,ticks,title,xname,mid=False,stepped=False):
    X=lambda x:left+(x-xs[0]+(.45 if stepped else 0))/(xs[-1]-xs[0]+(.90 if stepped else 0))*width
    Y=lambda y:top+(1-y/cap)*height
    label(left,top-14,title,bold=True)
    for f in [0,.25,.5,.75,1]:
        y=Y(f*cap)
        line(left,left+width,y,y,'#bac6d9' if f==0 else '#e5e9ef')
        if f in [0,.5,1]:label(left-8,y+5,f'{100*f*cap:g}%','end')
    for x,text in ticks:label(X(x),Y(0)+20,text,'middle')
    if xname:label(left+width/2,Y(0)+42,xname,'middle')
    return X,Y
def series(X,Y,xx,stats,connected=True):
    for which in ('band','line'):
        for k,vals in stats.items():
            c=colors[k]
            def points(j):
                return [f'{X(x):.2f},{Y(row[j]):.2f}' for x,row in zip(xx,vals)]
            if which=='band':
                if k=='control':continue
                hull=' '.join(points(1)+points(2)[::-1])
                body.append(f'<polygon points="{hull}" fill="{c}" opacity=".13"/>')
            else:
                pts=' '.join(points(0));dash='5 3' if k=='control' else 'none'
                body.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="{2 if k=="control" else 2.25}" stroke-dasharray="{dash}" stroke-linejoin="round"/>')
                for x,row in zip(xx,vals):
                    body.append(f'<circle cx="{X(x):.1f}" cy="{Y(row[0]):.1f}" r="{2.2 if k=="control" else 3.0}" fill="{c}"/>')
def cap_for(maximum):
    return next(t for t in [.02,.04,.06,.08,.1,.15,.2,.3,.4,.5,.6,.8,1.] if t>=maximum)
def results():
    start(536,'Final success on three tasks','Points give mean single-attempt success over three training seeds. Shading spans the seeds. The green dashed line compares task-specific reference rules. Subset Sum panels use separate vertical scales.')
    legend()
    by={r['panel']:r for r in read('results.csv')}
    for panel in range(4):
        left=48+(panel%2)*409
        top=68+(panel//2)*248
        if panel==0:
            labels=['random-12','random-16','uf20-91','uf50-218']
            xs=list(range(4))
            ticks=list(enumerate(['Random 12','Random 16','UF20','UF50']))
            title='3-SAT';xname='Test set and number of variables'
        elif panel==1:
            xs=[4,8,12,16,24,32,40,48,54]
            labels=[f'hidden-{x}' for x in xs]
            ticks=[(x,x) for x in xs]
            title='Sudoku';xname='Blank cells'
        else:
            m=15 if panel==2 else 127
            xs=[8,16,20,24,32,40]
            labels=[f'weights{m}-{x}' for x in xs]
            ticks=[(x,x) for x in xs]
            title=f'Subset Sum · integers 1–{m}';xname='Items'
        stats={k:[[float(by[l][k+j]) for j in ('','_lo','_hi')] for l in labels] for k in RULES}
        stats['control']=[[float(by[l]['heuristic' if panel<2 else 'uniform'])]*3 for l in labels]
        cap=1 if panel<2 else cap_for(max(row[2] for vals in stats.values() for row in vals))
        X,Y=axis(left,top,340,161,cap,xs,ticks,title,xname,stepped=panel==0)
        if panel==0:
            for x,k in enumerate(labels):
                for i,(name,vals) in enumerate(stats.items()):
                    mid,lo,hi=vals[x]
                    xp=X(x)+12*(i-1.5)
                    if name=='control':
                        line(xp-6,xp+6,Y(mid),Y(mid),colors[name],2.3,'4,2')
                    else:
                        line(xp,xp,Y(lo),Y(hi),colors[name],1.45)
                        body.append(f'<circle cx="{xp}" cy="{Y(mid)}" r="3.5" fill="{colors[name]}"/>')
        else:series(X,Y,xs,stats)
    finish('held-out.svg')
def learn():
    start(478,'Training success and held-out success by batch','Each point averages three runs. Training uses 100 preceding batches. Validation uses the same fixed examples at each checkpoint.')
    legend(False)
    curve=read('curves.csv')
    for col,task in enumerate(['sat','sudoku','sum']):
        for typ in ['training','heldout']:
            xs=list(range(400,2401,400))
            stats={}
            for k in RULES:
                stats[k]=[]
                for j in xs:
                    pts=[float(r[typ]) for r in curve if r['task']==task and r['rule']==k and int(r['batch'])==j]
                    assert len(pts)==3
                    stats[k].append([mean(pts),min(pts),max(pts)])
            row=typ=='heldout'
            name=(['3-SAT · 12 variables','Sudoku · 12 blanks','Subset Sum · 16 items'] if row else ['3-SAT · training','Sudoku · training','Subset Sum · training'])[col]
            cap=1 if task!='sum' else cap_for(max(z[2] for p in stats.values() for z in p))
            X,Y=axis(47+col*272,70+row*209,211,141,cap,xs,[(x,f'{x:,}') for x in [400,1200,2400]],name,'Training batches' if row else '')
            series(X,Y,xs,stats)
    finish('learning.svg')
if __name__=='__main__':results();learn()
