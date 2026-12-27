"""Retrospective recalibration with a common reliability target.
No test history enters the choice of u. Direct is required for every gate.
"""
from protocol import *
from dataclasses import replace
from functools import lru_cache
from fractions import Fraction as Q
gamma=Q(1,20)
floors=[Q(1,2),Q(3,4),Q(9,10)]
@lru_cache(None)
def designs(d):
    v=hull(Oracle(d));audit_vertices(d,v)
    return v
def relaxed(d,r):
    return direct(d)<=gamma*r*d.den
def limit(d,r):
    l=0;h=d.a-d.L+1
    while l+1<h:
        u=(l+h)//2
        if relaxed(replace(d,u=u),r):h=u
        else:l=u
    return h if h<=d.a-d.L else None

def exactU(base,r):
    # E at R=1 is at least this hypergeometric tail, independent of u
    # only under additional conditions. Do not use it to prune the search.
    begin=limit(base,1)
    if begin is None:return None
    for u in range(begin,base.a-base.L+1):
        d=replace(base,u=u)
        if at(designs(d),d.den*r)[0]<=gamma:return u
    return None

def grid():
    # Compare guaranteed candidates at the same L and fixed rankings.
    # Search L at or below the original harm tolerance. Each L uses the
    # first u passing its test. No claim of global yield optimality.
    output=[];cache=[]
    for name in ['previous','resize']:
        orig=cases()[name]
        for L in range(orig.L+1):
            b=replace(orig,L=L)
            for r in floors:
                ua=limit(b,r)
                # If a calibrated upper threshold is absent, show infeasibility
                # whenever one explicit history has R>=r and E>gamma*R.
                # Otherwise run all thresholds starting at the baseline.
                ub=exactU(b,r)
                assert ua is None or (ub is not None and ub<=ua)
                output.append(dict(policy=name,rho=float(r),L=L,unconditional_u=limit(b,1),
                      scalar_u=ua,sharp_u=ub))
                for method,u in [('scalar',ua),('sharp',ub)]:
                    if u is None:continue
                    d=replace(b,u=u)
                    v=designs(d);assert at(v,r*d.den)[0]<=gamma
                    cache.append(dict(method=method,policy=name,rho=str(r),design=vars(d),
                         direct=direct(d),den=d.den,vertices=getverts(v)))
        print(name,len(output),designs.cache_info(),flush=True)
    table('results/thresholds.csv',output);dump('results/calibration.json',cache)
    return output

def predictions():
    data=load('inputs/lists.json')
    @lru_cache(None)
    def outcomes(name,L,u,group):
        rows=[r for r in data if r['policy']==name and r['group']==group]
        assert len(rows)==(6 if group=='train' else 4)
        d=replace(spec(rows[0]),u=u,L=L)
        y=[history_score(d,encode(r)) for r in rows]
        n=d.den*len(y)
        z={k:sum(c[k] for c in y) for k in y[0]}
        return dict(**{k:Q(v,n) for k,v in z.items()},
             cond=Q(z['e'],z['r']) if z['r'] else None,
             profiles=[(r['profile'],c) for r,c in zip(rows,y)])
    rows=[];individual=[]
    for name in ['previous','resize']:
        for r in floors:
            for key in ['scalar','sharp']:
                def candidates():
                    for z in load('results/calibration.json'):
                        if z['policy']!=name or r!=Q(z['rho']) or key!=z['method']:continue
                        d=spec(z['design'])
                        train=outcomes(name,d.L,d.u,'train')
                        # Maximize net on six old lists. Require that design
                        # has the specified release probability on the training mixture.
                        if train['r']>=r:yield (train['net'],-d.L,d.u,d)
                v=max(candidates(),default=None)
                desc=dict(policy=name,rho=float(r),method=key)
                if not v:
                    rows.append(dict(**desc,fit='no eligible candidate'));continue
                net,_,_,d=v
                t=outcomes(name,d.L,d.u,'train');h=outcomes(name,d.L,d.u,'stable')
                envelope=at(designs(d),d.den*r)[0]
                assert direct(d)<=gamma*d.den and envelope<=gamma
                if h['r']>=r:assert h['cond']<=envelope
                if h['r']:
                    assert at(designs(d),d.den*h['r'])[0]>=h['cond']
                rows.append(dict(**desc,fit='eligible',L=d.L,u=d.u,upper_at_floor=float(envelope),
                          fit_net=float(net),fit_release=float(t['r']),test_release=float(h['r']),
                          floor_satisfied=int(h['r']>=r),test_net=float(h['net']),test_joint=float(h['e']),
                          test_cond=float(h['cond']) if h['r'] else None))
                for label,c in h['profiles']:
                    individual.append(dict(**desc,L=d.L,u=d.u,profile=label,R=c['r']/d.den,E=c['e']/d.den,
                          conditional=c['e']/c['r'] if c['r'] else None,net=c['net']/d.den,meets=int(c['r']>=r*d.den)))
    keys=dict.fromkeys(max(rows,key=len))
    table('results/tuned.csv',[{**keys,**r} for r in rows])
    table('results/tuned_profiles.csv',individual)
if __name__=='__main__':grid();predictions()
