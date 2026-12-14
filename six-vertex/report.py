"""Aggregate the per-graph evidence in runs. No neural or plotting dependencies."""
from pathlib import Path
import csv,itertools,statistics,math
from collections import defaultdict
def read(pattern):
    for f in sorted(Path('runs').glob(pattern)):
        with f.open() as h:yield from csv.DictReader(h)
def groups(rows,fields):
    d=defaultdict(list)
    for row in rows:d[tuple(row[k] for k in fields.split())].append(row)
    return sorted(d.items())
def write(path,header,rows):
    with open(path+'.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow(header.split());w.writerows(rows)
def total(rs,k):return sum(int(r[k]) for r in rs)
def mean(rs,k):return statistics.mean(float(r[k]) for r in rs)
def pct(rs):return round(100*total(rs,'wins')/total(rs,'draws'),4)
def summary():
    data=list(read('*-eval.csv'))+list(read('extra-*.csv'))
    for row in read('event-test-*.csv'):
        row.update(mode='event',step='2400',rule='poisson' if row['cycles']=='1' else 'poisson-continue4')
        data.append(row)
    out=[]
    for keys,rows in groups(data,'step tag mode rule'):
        rates=[pct(rs) for s,rs in groups(rows,'seed')]
        assert len(rates)==3
        out.append([*keys,total(rows,'wins'),total(rows,'draws'),pct(rows),*rates])
    write('results','batch tag mode rule successes trials pct seed11 seed23 seed47',out)
    out=[]
    for k,r in groups(read('critical.csv'),'tag mode'):
        out.append([*k,*[total(r,t) for t in ['viable','decisions','same_as_greedy']]])
    write('branches','tag mode viable decisions same_as_greedy',out)
    out=[]
    for k,r in groups(read('clock.csv'),'steps'):
        out.append([*k,mean(r,'exact'),mean(r,'grid'),mean(r,'tv')])
    write('clocks','steps exact grid tv',sorted(out,key=lambda r:int(r[0])))
    out=[]
    for k,r in groups(read('distract.csv'),'mode case'):out.append([*k,total(r,'wins'),total(r,'draws'),pct(r)])
    write('distractors','mode case wins draws pct',out)
    out=[]
    for mode,seed in itertools.product(('ar','flow','entropy','event'),(11,23,47)):
        r=list(read(f'{mode}-{seed}.csv'))
        assert len(r)==2400
        out.append([mode,seed,sum(int(x['mixed'])>0 for x in r[-1000:]),total(r[-1000:],'mixed'),max(float(x['maxerr']) for x in r)])
    write('training','mode seed active_last1000 mixed_groups_last1000 max_replay_error',out)
    ref={(x['seed'],x['graph']):x for x in read('clock.csv') if x['steps']=='5'}
    last=[x for x in read('clock-audit.csv') if x['bin']=='5']
    assert len(last)==len(ref)==288
    for row in last:
        check=ref[row['seed'],row['index']]
        assert abs(float(row['ctmc'])-float(check['exact']))<1e-9
        assert abs(float(row['parallel'])-float(check['grid']))<1e-9
    out=[]
    for keys,r in groups(read('clock-audit.csv'),'bin'):
        fields=list(r[0])[4:]
        out.append([*keys,*[mean(r,f) for f in fields]])
    write('transitions','bin '+' '.join(fields),out)
    out=[]
    for k,r in groups(read('visits.csv'),'tag rule'):
        out.append([*k,total(r,'trials'),total(r,'wins'),total(r,'blocked'),total(r,'missed')])
    write('coverage','tag rule trials wins blocked missed',out)
    out=[]
    for k,r in groups(read('guided-*.csv'),'tag mode calls checks'):
        out.append([*k,total(r,'trials'),total(r,'wins'),total(r,'wins')/total(r,'trials')])
    write('guided','tag mode calls checks trials wins solve_rate',out)
    out=[]
    for k,r in groups(read('qtest-*.csv'),'tag mode depth'):
        out.append([*k,*[mean(r,t) for t in ['best_action','viable','regret','gain']]])
    write('ranking','tag mode depth best_action viable regret gain',out)
    out=[]
    for k,r in groups(read('qlearn-*.csv'),'mode n'):
        out.append([*k,len(r)*64,total(r,'positives')])
    write('signal','mode n trials wins',out)
    check={(x['seed'],x['graph']):float(x['exact_solve']) for x in read('qtest-*.csv') if x['tag']=='dense' and x['mode']=='actor' and x['depth']=='0'}
    out=[]
    for (mode,step),r in groups(read('survival-*.csv'),'mode write'):
        assert len(r)==len(check)==192
        for row in r:
            assert abs(sum(float(row[k]) for k in ['survival','cumulative_invalid','cumulative_doomed'])-1)<1e-8
            if mode=='actor' and step=='23':
                assert abs(float(row['survival'])-check[row['seed'],row['graph']])<1e-6
        cost=23 if mode=='actor' else (30 if '_' in mode else 46)
        out.append([mode,cost,int(step),*[mean(r,t) for t in ['survival','cumulative_invalid','cumulative_doomed','two_draws','three_draws','four_draws']]])
    write('values','mode calls_per_complete_draw step survival immediate_conflict legal_dead_end survival_two_draws survival_three_draws survival_four_draws',sorted(out))

if __name__=='__main__':
    summary()
