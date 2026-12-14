"""Render the matched experiments as accessible vector figures with no external dependencies."""
from collections import defaultdict
from statistics import mean
from pathlib import Path
from xml.etree import ElementTree
from summarize import SIZES,read
COLORS={'fixed':'#6b7081','order':'#195b9d','editor':'#b14314'}
NAMES={'fixed':'Fixed-order AR','order':'Learned-order AR','editor':'Parallel editor'}
LABELS={'grpo':'GRPO','ac':'Actor–critic'}
def start(h,title,desc):
    global lines
    lines=[f'<svg xmlns="http://www.w3.org/2000/svg" width="820" height="{h}" viewBox="0 0 820 {h}" font-family="Times New Roman, Times, serif" font-size="15" fill="#161e2e">',
           f'<title>{title}</title>',f'<desc>{desc}</desc>',f'<rect width="820" height="{h}" fill="white"/>']
def txt(x,y,s,anchor='start',bold=False,fill='#161e2e'):
    weight='bold' if bold else 'normal'
    lines.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}">{s}</text>')
def horizontal(x,x2,y,c='#d9e1eb',w=1.):
    lines.append(f'<path d="M{x} {y} H{x2}" stroke="{c}" stroke-width="{w}"/>')
def save(file):
    s='\n'.join([*lines,'</svg>'])+'\n'
    ElementTree.fromstring(s)
    Path(file).write_text(s)
def legend():
    for x,p in zip((125,312,522),COLORS):
        horizontal(x,x+30,15,COLORS[p],2.7)
        txt(x+37,20,NAMES[p])
def frame(est,data,keys,ticks,lo,hi,top,height,title,xlabel,dots):
    left=50+(407 if est=='ac' else 0)
    width=341
    X=lambda i:left+(i-lo)*width/(hi-lo)
    Y=lambda y:top+(1-y)*height
    txt(left,top-11,title,bold=True)
    for y in (0,.25,.5,.75,1.):
        horizontal(left,left+width,Y(y),'#bfc9d7' if y==0 else '#e3e9f1')
        if y in (0,.5,1):txt(left-7,Y(y)+5,str(int(y*100))+'%','end')
    for i in ticks:txt(X(i),Y(0)+20,f'{i:,}','middle')
    if xlabel:txt(left+width/2,Y(0)+44,xlabel,'middle')
    for p,c in COLORS.items():
        def points(fn):
            return [f'{X(j):.1f},{Y(fn(data[est,p,j])):.1f}' for j in keys]
        assert all(len(data[est,p,j])==3 for j in keys)
        hull=' '.join(points(max)+points(min)[::-1])
        lines.append(f'<polygon points="{hull}" fill="{c}" opacity=".12"/>')
    for p,c in COLORS.items():
        pts=' '.join(f'{X(j):.1f},{Y(mean(data[est,p,j])):.1f}' for j in keys)
        lines.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2.3" stroke-linejoin="round"/>')
        if dots:
            for j in keys:
                lines.append(f'<circle cx="{X(j):.1f}" cy="{Y(mean(data[est,p,j])):.1f}" r="3.1" fill="{c}"/>')
def graphs():
    data=defaultdict(list)
    for r in read('performance-by-seed.csv'):
        for n in SIZES:data[r['estimator'],r['policy'],n].append(float(r[f'dense{n}']))
    start(295,'Success on dense graphs at n minus one calls','Each line averages three training seeds. Shaded regions show their full range.')
    legend()
    for est in LABELS:
        frame(est,data,SIZES,SIZES,12,40,64,177,LABELS[est]+' · Dense test success','Vertices',True)
    save('transfer.svg')
    start(488,'Learning curves for all six policies','Training and validation success. Each band spans the three training seeds.')
    legend()
    for row,(file,key,label) in enumerate([('learning.csv','success','Training'),('validation-by-seed.csv','validation','Validation')]):
        data=defaultdict(list)
        for r in read(file):data[r['estimator'],r['policy'],int(r['batch'])].append(float(r[key]))
        for est in LABELS:
            step=100 if row==0 else 400
            frame(est,data,range(step,2401,step),range(0,2401,600),0,2400,63+216*row,150,LABELS[est]+' · '+label, 'Training batches' if row else '',row==1)
    save('learning.svg')
def heat():
    data={(r['estimator'],int(r['n']),int(r['calls'])):float(r['success']) for r in read('editor-budgets.csv')}
    start(331,'Single-trajectory success on dense graphs by actor calls and graph size','One editor attempt per graph and training seed. Rows show vertices, columns show calls, cells show percent success.')
    for est,offset in zip(LABELS,(0,411)):
        x0=offset+51
        txt(x0,20,LABELS[est]+' · Success (%)',bold=True)
        txt(x0-21,47,'n','middle')
        for j,k in enumerate((5,10,20,40,80,160,320)):
            txt(x0+24.5+49*j,47,str(k),'middle')
            for i,n in enumerate(SIZES):
                y=54+29*i
                x=x0+49*j
                if not j:txt(x0-21,y+19,str(n),'middle')
                q=data[est,n,k]
                rgb=tuple(round(a*(1-q)+b*q) for a,b in zip((242,247,253),(13,66,127)))
                bg='#%02x%02x%02x'%rgb
                lines.append(f'<rect x="{x}" y="{y}" width="48" height="28" fill="{bg}"/>')
                txt(x+24,y+19,str(int(100*q+.5)),'middle',fill='white' if q>.66 else '#06101b')
        txt(x0+171,312,'Calls in one trajectory','middle')
    save('editor-budgets.svg')
if __name__=='__main__':graphs();heat()
