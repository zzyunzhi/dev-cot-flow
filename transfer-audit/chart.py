from summarize import read
from pathlib import Path
data=read('evaluation.csv')
palette=[('fixed','Fixed-order AR','#305b91'),('order','Learned-order AR','#a04712'),('flow','Parallel flow','#0e7465')]
def entry(m,metric,density,n,s):
    x,=[float(r[metric]) for r in data if r['batch']=='2400' and r['n']==str(n) and r['panel']==density and r['seed']==str(s) and r['policy']==m and r['clock']=='bridge']
    return x
def pane(metric,density):
    title=density.title()+' graphs  ·  pass@'+metric[-1]
    lines=['<svg viewBox="0 0 388 220" role="img" xmlns="http://www.w3.org/2000/svg">','<title>'+title+'</title>']
    add=lines.append
    def text(x,y,value,anchor='start',size=13,color='#465773',weight=400):
        add(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{value}</text>')
    def line(x1,y1,x2,y2,color,w=1):
        add(f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{color}" stroke-width="{w}"/>')
    def x(p):return round(114+206*p,2)
    text(3,17,title,size=15,weight=650,color='#192639')
    for j in range(5):
        text(x(j/4),38,str(25*j)+'%','middle',11.5)
        line(x(j/4),45,x(j/4),211,'#d8e0eb')
    line(3,128,386,128,'#d8e0eb')
    summaries=[]
    for g,n in enumerate((24,40)):
        y=54+g*87
        text(3,y,str(n)+' vertices',size=12,weight=650)
        for i,(m,label,color) in enumerate(palette):
            a=[entry(m,metric,density,n,s) for s in [11,23,47]]
            mu=entry(m,metric,density,n,'all')
            assert abs(mu-sum(a)/3)<1e-8
            row=y+17+i*21
            text(3,row+4,label,size=11.9,color=color,weight=550)
            line(x(min(a)),row,x(max(a)),row,color,1.6)
            for j,v in enumerate(a):
                add(f'<circle cx="{x(v)}" cy="{row}" r="3.1" fill="white" stroke="{color}" stroke-width="1.4"><title>Seed {[11,23,47][j]} · {v*100:.2f}%</title></circle>')
            add(f'<circle cx="{x(mu)}" cy="{row}" r="5.1" fill="{color}" stroke="white" stroke-width="1.1"/>')
            text(385,row+4,f'{100*mu:.2f}%','end',13,color,600)
            summaries.append(f'{n} vertices, {label}, {100*mu:.2f}%')
    lines.insert(2,'<desc>'+'. '.join(summaries)+'.</desc>')
    add('</svg>')
    return '\n'.join(lines)
def plot():
    out=['<figure id="board-budget">','<figcaption id="color-transfer"><strong>Generalization from six vertices</strong> · 2,400 training batches</figcaption>',
    '<div class="transfer-key"><span><b aria-hidden="true">●</b> Pooled success</span><span><b aria-hidden="true">○</b> Three seeds (points can overlap)</span><span>24 vertices · 96 graphs per density</span><span id="size-40">40 vertices · 48 per density</span></div>',
    '<div class="transfer-grid">']
    for metric in ['pass1','pass4']:
        for density in ['sparse','dense']:out.append(pane(metric,density))
    return '\n'.join(out+['</div>','</figure>'])
if __name__=='__main__':Path('chart.html').write_text(plot())
