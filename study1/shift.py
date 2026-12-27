"""After unblinding. Whole-list contamination, conditional-risk and matched utility radii."""
from protocol import *
from dataclasses import replace
from itertools import product
from fractions import Fraction as Q
from functools import lru_cache
from random import Random

def downside(d,high):
    """Exact max of net(high)-net(d.u) on a common history and mask. No harm truncation."""
    assert d.u<high<=d.a-d.L
    A,a,L,u,m=d.A,d.a,d.L,d.u,d.m
    C=pascal(A)
    @lru_cache(None)
    def left(t,s,k,hi):
        if hi<0 or k<0 or k>t+s:return 0
        if hi>=min(k,t):return C[t+s][k]
        return sum(C[t][i]*C[s][k-i] for i in range(max(0,k-s),hi+1))
    def edge(j,b,p):
        if b<L or p<u or j<L+u+m:return 0
        v=0;t=j-b-p;s=A-j-1
        for g in range(u,min(high,p+1,a-L)):
            v+=C[p][g]*(b-L-p+g)*left(t,s,a-L-1-g,j-L-m-g)
        return C[b][L]*v
    def end(b,p):
        t=A-b-p
        return sum(C[b][h]*C[p][g]*C[t][a-h-g]*(b-h-p+g)
                   for h in range(min(L,b)+1) for g in range(u,min(p+1,high)) if 0<=a-h-g<=t)
    # Layer j: all paths with exactly j symbols. Keep only the maximal integer payoff.
    V=[[0]];back=[]
    for j in range(1,A+1):
        W=[];B=[]
        for b in range(j+1):
            row=[];dec=bytearray(j+1-b)
            for p in range(j+1-b):
                val=V[b][p] if b+p<j else None
                if p and (val is None or V[b][p-1]>val):
                    val=V[b][p-1];dec[p]=1
                if b:
                    x=V[b-1][p]+edge(j-1,b-1,p)
                    if val is None or x>val:val=x;dec[p]=2
                row.append(val)
            W.append(row);B.append(dec)
        V=W;back.append(B)
    value,b,p=max((x+end(b,p),b,p) for b,row in enumerate(V) for p,x in enumerate(row))
    seq=[]
    for layer in reversed(back):
        choice=layer[b][p];seq.append('0+-'[choice]);b-=choice==2;p-=choice==1
    z=''.join(reversed(seq))
    assert value==history_score(replace(d,u=high),z)['net']-history_score(d,z)['net']>=0
    return value,z

def check():
    rng=Random(20261227)
    for case in range(45):
        A=rng.randrange(3,8);a=rng.randrange(2,A);L=rng.randrange(a-1)
        high=rng.randint(2,a-L);u=rng.randint(1,high-1)
        d=Design(A,a,L,u,0,rng.randrange(A-a+1))
        y=replace(d,u=high)
        ref=max(history_score(y,z)['net']-history_score(d,z)['net']
                for z in map(''.join,product('+-0',repeat=A)))
        assert downside(d,high)[0]==ref
    print('45 matched design checks passed.')

def analyze():
    d=Design(130,53,3,14,15,20);D=d.den
    defs={'exact':d,'scalar':replace(d,u=16),'resize':replace(d,u=16,L=4)}
    down,witness=downside(d,16)
    points={};info={};results=[]
    assert down>0
    for arm,x in defs.items():
        v=hull(Oracle(x));audit_vertices(x,v)
        w=max(v,key=lambda i:20*i.e-i.r)
        info[arm]=dict(vertex=getverts([w])[0],worst_excess_times_20=20*w.e-w.r,
                       min_rate=str(need(v)),upper_at_half=str(at(v,Q(D,2))[0]))
        assert 20*w.e>w.r
    raw=load('fresh/results/counts.json')
    for grp in ['new','old']:
        data=raw if grp=='new' else {r['profile']:{arm:history_score(x,encode(r)) for arm,x in defs.items()}
                  for r in mainrows() if r['policy']=='resize'}
        assert len(data)==4
        points[grp]=data
        for k,c in data.items():
            diff={f:c['exact'][f]-c['scalar'][f] for f in ('r','e','net','gain','harm','changed')}
            assert diff['r']>0 and diff['e']>=0
            results.append(dict(sample=grp,profile=k,**{f:v/D for f,v in diff.items()},
              added_error=diff['e']/diff['r'],added_net=diff['net']/diff['r']))
    rows=[];cert=[]
    for subset in [('new',),('old',),('new','old')]:
        pool=[k for s in subset for k in points[s].values()]
        for model in ('equal','any'):
            aggregate=(lambda vals:Q(sum(vals),len(vals))) if model=='equal' else min
            for arm,desc in info.items():
                base=aggregate([k[arm]['r']-20*k[arm]['e'] for k in pool])
                low=aggregate([k[arm]['r'] for k in pool])
                loss=desc['worst_excess_times_20']
                cut=Q(base,base+loss) if base>=0 else None
                margin=aggregate([k['exact']['net']-k['scalar']['net'] for k in pool])
                ratecut=1-Q(D,2*low) if 2*low>=D else None
                yieldcut=Q(margin,margin+down) if arm=='exact' and margin>=0 else None
                if cut is not None:assert (1-cut)*base==cut*loss
                if yieldcut is not None:assert (1-yieldcut)*margin==yieldcut*down
                specrow=dict(history='_'.join(subset),weights=model,arm=arm)
                stats=dict(conditional_cut=cut,half_floor_cut=ratecut,net_cut=yieldcut,
                      min_release=low/D,slack=base/(20*D),min_uplift=Q(margin,D) if arm=='exact' else None)
                cert.append({**specrow,**{k:str(v) if v is not None else None for k,v in stats.items()}})
                rows.append({**specrow,**{k:float(v) if v is not None else None for k,v in stats.items()}})
    table('results/shift.csv',rows)
    table('results/additions.csv',sorted(results,key=lambda r:(r['sample'],r['profile'])))
    dump('results/shift.json',dict(den=D,loss=down,history=witness,arms=info,bounds=cert))
    print('Downside',down,'/',D,down/D,witness)
    print('New arbitrary',rows[3])
if __name__=='__main__':
    assert __debug__
    check();analyze()
