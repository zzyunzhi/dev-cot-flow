"""Post-hoc one-step diagnostics. The solver never sees oracle answers."""
from statistics import mean

def site_metrics(blanks,forced,d,risk):
    assert forced and len(blanks)>len(forced)
    f=sum(d[i] for i in forced)
    rf=mean(risk[i] for i in forced)
    free=[i for i in blanks if i not in forced]
    ru=mean(risk[i] for i in free)
    uniform=mean(risk.values())
    grouped=f*rf+(1-f)*ru
    learned=sum(d[i]*risk[i] for i in blanks)
    return dict(blanks=len(blanks),forced=len(forced),uniform_forced=len(forced)/len(blanks),
                picked_forced=f,uniform=uniform,grouped=grouped,learned=learned,avg_forced_risk=rf,
                avg_other_risk=ru)

def logic_path(formula,boards,sites,selectors,values):
    # On a viable prefix, a Boolean literal is impossible if adding it makes a contradiction.
    known=formula.propagate(0,1)
    assert known!=-1
    probe=None
    death=''
    label='solved'
    for t,(s,i) in enumerate(zip(boards,sites)):
        local=formula.forces(s)
        if selectors and probe is None:
            blanks=[k for k,v in enumerate(s) if v==2]
            forced=[k for k in blanks if local[k]]
            if 0<len(forced)<len(blanks):
                assert max(local[k] for k in blanks)<=2
                risk={}
                for k in blanks:
                    risk[k]=sum(values[t][k][v] for v in range(2) if formula.propagate(known,1<<(2*k+v))==-1)
                probe=dict(step=t,**site_metrics(blanks,forced,selectors[t],risk))
        assert s[i]==2
        c=boards[t+1][i]
        known=formula.propagate(known,1<<(2*i+c))
        if known==-1:
            label='immediate' if local[i]&(1<<c) else 'legal_dead_end'
            death=t+1
            break
    return label,death,probe
