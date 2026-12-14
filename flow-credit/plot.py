"""Draw the paired learning curves. Equal weight per seed and validation panel."""
from collections import defaultdict
from statistics import mean
from pathlib import Path
from summarize import read, SEEDS, ARMS
from xml.etree import ElementTree as ET

train=defaultdict(dict)
valid=defaultdict(dict)
for r in read('learning.csv'):
    train[r['arm'],int(r['end_batch'])][int(r['seed'])]=float(r['success'])
rows=defaultdict(list)
for r in read('validation-curves.csv'):
    rows[r['arm'],int(r['batch']),int(r['seed'])].append(int(r['valid'])/int(r['trials']))
for (a,j,s),v in rows.items():
    assert len(v)==6
    valid[a,j][s]=mean(v)
assert len(train)==96 and len(valid)==24
assert all(set(x)==set(SEEDS) for x in (*train.values(),*valid.values()))
for r in read('by-seed.csv'):
    assert abs(valid[r['arm'],2400][int(r['seed'])]-float(r['validation']))<1e-9

parts=['<svg xmlns="http://www.w3.org/2000/svg" width="820" height="486" viewBox="0 0 820 486" font-family="Times New Roman, Times, serif" font-size="15" fill="#161e2e">',
       '<title>Flow success during training and validation across three training seeds</title>',
       '<desc>Columns compare GRPO and actor–critic. Rows show success during training and on validation graphs. Each line averages three seeds. Its band spans the seed range.</desc>',
       '<rect width="820" height="486" fill="white"/>']
def text(x,y,s,anchor='start',weight='normal'):
    parts.append(f'<text x="{x}" y="{y}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')
def line(x1,y1,x2,y2,color,width=1):
    parts.append(f'<path d="M{x1} {y1} H{x2}" stroke="{color}" stroke-width="{width}"/>')
colors=['#23569a','#b74818']
for x,s,c in zip((173,406),('Uniform redraw','Two-call memory half-life'),colors):
    line(x,15,x+29,15,c,2.5)
    text(x+38,20,s)
for column,(arm,label) in enumerate([('group','GRPO'),('critic','Actor–critic')]):
    left=49+407*column
    width=342
    for row,(data,step,name) in enumerate([(train,100,'Training'),(valid,400,'Validation')]):
        top=63+211*row
        height=151
        X=lambda j: left+j/2400*width
        Y=lambda v: top+(1-v)*height
        text(left,top-11,label+' · '+name,'start','bold')
        for f in [1,.75,.5,.25,0]:
            line(left,Y(f),left+width,Y(f),'#b6c3d1' if f==0 else '#e0e6ee')
            if f in [0,.5,1]:text(left-8,Y(f)+5,str(int(100*f))+'%','end')
        for x in [0,600,1200,1800,2400]:
            text(X(x),top+height+19,f'{x:,}','middle')
        for h,c in enumerate(colors):
            a=arm+str(2*h)
            xs=list(range(step,2401,step))
            def points(fn):
                return [f'{X(j):.1f},{Y(fn(data[a,j].values())):.1f}' for j in xs]
            hull=' '.join(points(max)+points(min)[::-1])
            parts.append(f'<polygon points="{hull}" fill="{c}" opacity=".13"/>')
            p=' '.join(points(mean))
            parts.append(f'<polyline points="{p}" fill="none" stroke="{c}" stroke-width="2.25" stroke-linejoin="round"/>')
            if row:
                for j in xs:
                    parts.append(f'<circle cx="{X(j):.1f}" cy="{Y(mean(data[a,j].values())):.1f}" r="3.2" fill="{c}"/>')
    text(left+width/2,471,'Training batches','middle')
parts.append('</svg>')
s='\n'.join(parts)+'\n'
ET.fromstring(s)
Path('curves.svg').write_text(s)
