"""Build a standalone comparison from scores.csv and memory.csv using the standard library."""
import csv
from pathlib import Path
root=Path(__file__).resolve().parent
with (root/'scores.csv').open() as f:
    scores={(r['domain'],int(r['n']),r['training'],r['strategy'],int(r['multiplier'])): tuple(float(r[a]) for a in ('mean','min_seed','max_seed')) for r in csv.DictReader(f)}
assert len(scores)==128
with (root/'memory.csv').open() as f:
    memory=list(csv.DictReader(f))
assert len(memory)==23
names={'fixed':'Fixed-order AR','order':'Learned-order AR','refine':'Refinement · retries','long':'Refinement · one run'}
colors={'fixed':'#566278','order':'#2255b6','refine':'#00796e','long':'#b84c16'}
keys=[1,2,4,8]
def panel(domain,n,train):
    title='Graph coloring' if domain=='color' else 'Boolean 2-SAT'
    def get(p,k):
        return scores[domain,n,train,p,k]
    s=f'<article><h3>{title}</h3><svg role="img" aria-label="Success on {title} by call budget. Full values in the following table." viewBox="0 0 430 230">'
    x=[46,158,270,382]
    for level in [0,25,50,75,100]:
        y=189-level*1.7
        s+=f'<path d="M46 {y}H401" stroke="#d7dee6"/><text x="37" y="{y+4}" text-anchor="end">{level}%</text>'
    for xx,k in zip(x,keys):
        s+=f'<text x="{xx}" y="212" text-anchor="middle">{k*(n-1)}</text>'
    for p in ['fixed','long','refine','order']:
        pos=[(xx,189-170*get(p,k)[0]) for xx,k in zip(x,keys)]
        path=' '.join(f'{xx},{y:.3f}' for xx,y in pos)
        dash=' stroke-dasharray="7 4"' if p=='long' else ''
        s+=f'<polyline points="{path}" fill="none" stroke="{colors[p]}" stroke-width="2.7"{dash}/>'
        for k,(xx,y) in zip(keys,pos):
            a,b,c=get(p,k)
            s+=f'<circle cx="{xx}" cy="{y}" r="4" fill="{colors[p]}" stroke="white"><title>{names[p]}, {k*(n-1)} calls, {a:.1%} (seed range {b:.1%}–{c:.1%})</title></circle>'
    s+='</svg><table><thead><tr><th>Actor calls</th>'+''.join(f'<th>{k*(n-1)}</th>' for k in keys)+'</tr></thead><tbody>'
    for p,label in names.items():
        s+=f'<tr><th scope="row" style="color:{colors[p]}">{label}</th>'
        for k in keys:
            a,b,c=get(p,k)
            best=' class="best"' if a==max(get(i,k)[0] for i in names) else ''
            s+=f'<td{best}>{a:.1%}<small>{b*100:.1f}–{c*100:.1f}</small></td>'
        s+='</tr>'
    return s+'</tbody></table></article>'
head="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Search at equal call budgets</title><style>
*{box-sizing:border-box}body{font:16px/1.52 -apple-system,BlinkMacSystemFont,Arial,sans-serif;color:#1b2b40;margin:0 auto;padding:30px 20px 62px;max-width:1110px}
h1,h2,h3{letter-spacing:-.025em;line-height:1.18}h1{font-size:clamp(29px,4.6vw,44px);margin:13px 0}h2{margin-top:1.5em}h3{font-size:20px;margin:14px 0 4px}
p{max-width:860px;margin:11px 0}a{color:#194fa7;text-underline-offset:3px}nav,.muted{color:#53637a;font-size:14px}
header{border-bottom:1px solid #bfcbd8;margin-bottom:16px;padding-bottom:10px}header p{font:20px/1.45 Georgia,serif}
label{display:inline-flex;gap:9px;align-items:center;margin:0 17px 12px 0;font-weight:600;font-size:14px}
select{background:#f4f7fb;border:1px solid #b5c3d6;border-radius:5px;padding:6px 10px;font:inherit;color:#1e477b}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:32px}
svg{width:100%;height:auto;display:block}text{font:12px -apple-system,Arial,sans-serif;fill:#4f6278}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}
th,td{text-align:right;padding:9px 4px;border-bottom:1px solid #dee5ee}th:first-child{text-align:left}
thead th{background:#f1f5f9;color:#42516b;font-size:13px}small{display:block;font-size:10px;color:#62718a;font-weight:400;white-space:nowrap}
.best{background:#eaf2ff;font-weight:700}.measured{max-width:820px}.results[hidden]{display:none}.results h2{font-size:18px;margin:4px 0;color:#465772}
details{border-top:1px solid #c5cfdd;margin-top:20px;padding:14px 0}summary{cursor:pointer;font-weight:650}
@media(max-width:940px){.pair{grid-template-columns:auto;gap:15px}body{max-width:680px}}
@media(max-width:500px){body{padding:18px 10px}table{font-size:12px}small{font-size:9px}td,th{padding:7px 2px}.measured{font-size:11px}thead th{font-size:11px}}
@media print{.results[hidden]{display:block}form{display:none}.results{break-inside:avoid}.pair{grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}table{font-size:10px}small{font-size:8px}body{max-width:none}}
</style>
<nav><a href="../../../inference-as-search.html#search-behavior">Inference as search</a> &nbsp;/&nbsp; Inference budgets &nbsp;·&nbsp; <a href="#memory">Memory</a> &nbsp;·&nbsp; <a href="README.md">Methods</a></nav>
<header><h1>Search at equal call budgets</h1><p>HEADLINE</p></header>
<form><label>Variables<select id="size"><option>40</option><option>24</option></select></label>
<label>Training<select id="train"><option value="grpo">GRPO</option><option value="ac">Actor–critic</option></select></label>
<label><input type="checkbox" id="spread">Show seed ranges (%)</label></form>
<p class="muted">Success by total actor calls per problem. The first three rows allow 1, 2, 4 or 8 attempts and check each final answer. The dashed line spends the entire budget on one refinement trajectory with one final check.</p>
"""
body=''
for n in (40,24):
    for t in ('grpo','ac'):
        label='GRPO' if t=='grpo' else 'Actor–critic'
        body+=f'<section class="results" id="p{n}{t}"><h2>{label} · {48 if n==40 else 96} dense problems per task · 3 training seeds</h2><div class="pair">'
        body+=panel('color',n,t)+panel('sat',n,t)+'</div></section>'
head=head.replace('HEADLINE','Learned-order AR led at every budget tested. Parallel refinement benefited more from retries than from extending a single trajectory, with one verifier check per attempt.')
foot="""<p class="muted">Each call evaluates one board. Fixed-order AR uses a smaller final attention query. Equal call counts can therefore differ in FLOPs and time. The highlighted cell gives the highest mean in each column.</p>
<details><summary>How we counted successes</summary>
<p>All 36 final checkpoints trained on sizes 6 to 15. We tested the original dense panels using both GRPO and actor–critic. Each domain had separate training. These panels have been used in earlier experiments.</p>
<p>For each problem and seed, we sampled 16 attempts of <em>n</em> − 1 calls. With <em>c</em> successes, we estimate the chance of a success in <em>k</em> attempts by averaging over all subsets of size <em>k</em>. This gives 1 − choose(16 − <em>c</em>, <em>k</em>) / choose(16, <em>k</em>). For one long run, we average four separate outcomes for each longer duration. The shorter endpoint of the dashed line shares the 16-attempt estimate. Averages weight problems equally within each seed, then weight the three training seeds equally.</p>
<p>All 20,736 archived outcomes replayed exactly. Additional draws brought the total to 103,680 terminal outcomes. The first three strategies match calls and checks. The single extended run uses just one check. AR writes each free variable once, so its extra budget goes to fresh attempts.</p></details>
<h2 id="memory">What stays in memory?</h2>
<p>All three solvers recompute full attention on the current assignment. None retains a KV cache between calls. The first attention layer sets the same peak for all three even though fixed order only computes a single query in layer two.</p>
<table class="measured"><caption style="text-align:left">Coloring · peak additional tensor storage in KiB</caption><thead><tr><th>Policy</th><th>One forward pass</th><th>39 calls</th><th>312 calls in one run</th></tr></thead><tbody>"""
def kib(p,func,calls):
    x,=[r for r in memory if r['domain']=='color' and r['policy']==p and r['function']==func and int(r['calls'])==calls]
    return f"{int(x['new_peak_B'])/1024:.1f}"
for p,label in [('fixed','Fixed-order AR'),('order','Learned-order AR'),('refinement','Parallel refinement')]:
    end=kib(p,'measure.trial',312) if p=='refinement' else '—'
    foot+=f'<tr><th>{label}</th><td>{kib(p,"actor",1)}</td><td>{kib(p,"measure.trial",39)}</td><td>{end}</td></tr>'
foot+="""</tbody></table><p class="muted">One 40-variable input, GRPO seed 11, FP32 on CPU. Peaks exclude weights and inputs already present at entry. A forward pass receives a relation matrix, board, time and optional mask. The sampler receives raw edges and builds the rest. The dashes mark AR runs that finish at 39 calls.</p>
<p>The standard coloring sampler allocates its random draws and clock times up front. Extending a run from 39 to 312 calls adds exactly 43,680 bytes. Streaming these inputs would leave the solver with a fixed-size board and quadratic attention workspace at any run length. Saving trajectories for diagnostics separately increases memory.</p>
<nav><a href="scores.csv">Mean scores</a> · <a href="by-seed.csv">Per seed</a> · <a href="differences.csv">Paired differences</a> · <a href="memory.csv">Memory profiles</a> · <a href="README.md">Design and reproduction</a></nav>
<script>
function show(){
 const key='p'+document.getElementById('size').value+document.getElementById('train').value;
 document.querySelectorAll('.results').forEach(e=>e.hidden=e.id!==key);
 document.querySelectorAll('small').forEach(e=>e.hidden=!document.getElementById('spread').checked);
}
document.querySelector('form').addEventListener('change',show);
show();
</script></html>"""
head=head.replace('*{box-sizing:border-box}', '*{box-sizing:border-box}small[hidden]{display:none}')
(root/'index.html').write_text(head+body+foot)
