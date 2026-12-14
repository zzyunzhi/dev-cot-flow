"""Render the matched experiments as accessible vector figures with no external dependencies."""
from collections import defaultdict
from statistics import mean
from pathlib import Path
from xml.etree import ElementTree
from analyze import read
SIZES=list(range(12,41,4))
COLORS={'fixed':'#6b7081','order':'#195b9d','refinement':'#b14314'}
NAMES={'fixed':'Fixed-order AR','order':'Learned-order AR','refinement':'Parallel refinement'}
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
def graphs(coloring):
    data=defaultdict(list)
    for r in read('color-success-by-seed.csv' if coloring else 'sat-success-by-seed.csv'):
        if coloring:
            if r['policy']=='editor':r['policy']='refinement'
        else:
            r['policy']=r['arm'].split('-')[0] if '-' in r['arm'] else 'refinement'
            r['estimator']='grpo' if r['arm'].endswith('grpo') or r['arm']=='group2' else 'ac'
        for n in SIZES:data[r['estimator'],r['policy'],n].append(float(r[f'dense{n}']))
    start(295,'Success on dense instances at n minus one calls','Each line averages three training seeds. Shaded regions show their full range.')
    legend()
    for est in LABELS:
        frame(est,data,SIZES,SIZES,12,40,64,177,LABELS[est]+' · Dense test success','Vertices' if coloring else 'Boolean variables',True)

    save('color-transfer.svg' if coloring else 'sat-transfer.svg')

if __name__=='__main__':
    graphs(True)
    if Path('sat-success-by-seed.csv').exists():graphs(False)
