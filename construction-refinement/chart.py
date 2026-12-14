"""Seed means and full seed ranges for a direct estimator comparison."""
from pathlib import Path
from statistics import mean
import csv,sys,collections
from xml.etree import ElementTree
ARMS=[('Fixed-order AR','fixed-grpo','fixed-ac'),('Learned-order AR','order-grpo','order-ac'),('Parallel refinement','group2','critic2')]
def curves(src,dest):
    with open(src) as f:rows=list(csv.DictReader(f))
    assert len(rows)==108
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="820" height="592" viewBox="0 0 820 592" font-family="Times New Roman,Times,serif" font-size="15" fill="#142138">',
       '<title>Training success, validation and dense 24-variable success by training batch</title>',
       '<desc>Each column compares GRPO and actor–critic within the same action rule. Lines show means over three training seeds and shading spans the seed range.</desc>',
       '<rect width="820" height="592" fill="white"/>']
    def text(x,y,t,anchor='start',bold=False,color='#142138'):
        w='bold' if bold else 'normal'
        s.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-weight="{w}">{t}</text>')
    def rule(x,X,y,c,w=1):
        s.append(f'<path d="M{x} {y} H{X}" stroke="{c}" stroke-width="{w}"/>')
    colors=['#204e91','#b33e16']
    for x,c,name in zip((275,410),colors,('GRPO','Actor–critic')):
        rule(x,x+26,16,c,2.6);text(x+34,21,name)
    for i,(title,g,a) in enumerate(ARMS):
        left=52+i*262
        width=224
        text(left+width/2,51,title,'middle',True)
        for r,(field,label) in enumerate([('train_rate','Training'),('validation','Validation'),('dense24','Dense test · 24 variables')]):
            top=94+r*166
            h=108
            X=lambda j:left+(j-400)/2000*width
            Y=lambda v:top+(1-v)*h
            text(left,top-11,label)
            for v in [0,.5,1]:
                rule(left,left+width,Y(v),'#c2c9d7' if v==0 else '#dee4ed')
                if i==0:text(left-9,Y(v)+5,str(int(100*v))+'%','end')
            for j in (400,1200,2000,2400):text(X(j),Y(0)+19,f'{j:,}','middle')
            for band in (True,False):
                for arm,c in zip((g,a),colors):
                    by=collections.defaultdict(list)
                    for row in rows:
                        if row['arm']==arm:
                            by[int(row['batch'])].append(float(row[field]))
                    assert len(by)==6 and all(len(q)==3 for q in by.values())
                    def line(fn):return [f'{X(t):.2f},{Y(fn(by[t])):.2f}' for t in sorted(by)]
                    if band:
                        hull=' '.join(line(max)+line(min)[::-1])
                        s.append(f'<polygon points="{hull}" fill="{c}" opacity=".135"/>')
                    else:
                        ps=' '.join(line(mean))
                        s.append(f'<polyline points="{ps}" fill="none" stroke="{c}" stroke-width="2.15" stroke-linejoin="round"/>')
                        for j in by:s.append(f'<circle cx="{X(j):.2f}" cy="{Y(mean(by[j])):.2f}" r="2.9" fill="{c}"/>')
        text(left+width/2,579,'Training batches','middle')
    s.append('</svg>')
    svg='\n'.join(s)
    ElementTree.fromstring(svg)
    Path(dest).write_text(svg)
if __name__=='__main__':
    curves('color-learning.csv','color-learning.svg')
    if Path('sat-learning.csv').exists():curves('sat-learning.csv','sat-learning.svg')
