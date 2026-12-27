"""Exact design envelopes and replay. Study I, exploratory IJAR study."""
from protocol import *

RHO=[Fraction(i,100) for i in (5,10,25,50,75,90,95,100)]
def replay():
    out=[];seen=set();by={}
    for row in load('inputs/lists.json'):
        if row['L'] is None:continue
        d=spec(row);z=encode(row)
        sig=row['rule_id']
        if sig not in by:by[sig]=history_score(d,z)
        c=by[sig]
        for src,dest in [('r','release'),('e','error'),('net','net'),('gain','gain'),('harm','harm'),
                         ('nonpos','nonpositive'),('over','over_cap'),('changed','changed')]:
            assert c[src]==row['integer'][dest],(row['id'],src)
        assert row['integer']['total']==d.den
        out.append(dict(id=row['id'],rule_id=sig,unique=int(sig not in seen),A=d.A,a=d.a,m=d.m,L=d.L,u=d.u,q=d.q,
                   **{k:v/d.den for k,v in c.items()},conditional=c['e']/c['r'] if c['r'] else None))
        seen.add(sig)
    print('Replayed',len(out),'rows',len(seen),'distinct rules',flush=True)
    table('results/replay.csv',out)
def compare():
    summary=[];exact={};cuts=[];observed=[]
    for k,d in cases().items():
        z=hull(Oracle(d));audit_vertices(d,z)
        E=max(v.e for v in z)
        floor=need(z);base=direct(d)
        r0=max(v.r for v in z if v.e==v.r)
        row=dict(policy=k,**vars(d),simultaneous=base/d.den,widest=E/d.den,
             difference=(base-E)/d.den,all_bad_until=r0/d.den,certain_release=z[-1].e/d.den,
             min_rate_5=float(floor) if floor!=None else None,direct_rate_5=20*base/d.den)
        exact[k]=dict(design=vars(d),den=d.den,direct=base,vertices=getverts(z),min_rate_5=str(floor))
        summary.append(row)
        print(k,'vertices',len(z),'5% floor',row['min_rate_5'],flush=True)
        for rho in RHO:
            v,s,lo,hi=at(z,rho*d.den)
            assert v<=min(1,E/(rho*d.den))
            cuts.append(dict(policy=k,floor=float(rho),nominal=min(1,float(Fraction(1,20)/rho)),
                        direct=min(1,float(base/(rho*d.den))),winner=min(1,float(E/(rho*d.den))),
                        upper=float(v),under_5=int(v<=Fraction(1,20)),slope=float(s),
                        low=lo.r/d.den,high=hi.r/d.den,
                        mix_high=float((rho*d.den-lo.r)/(hi.r-lo.r))))
        selected=[r for r in mainrows() if r['policy']==k]
        for t in selected+[None]:
            den=d.den*(1 if t else len(selected))
            def f(field):return sum(x['integer'][field] for x in ([t] if t else selected))
            r,e=f('release'),f('error');rate=Fraction(r,den)
            assert rate>0
            cap,s,_,_=at(z,rate*d.den)
            assert e<=cap*r
            observed.append(dict(policy=k,profile=t['profile'] if t else 'equal_mix',R=float(rate),E=e/den,
                conditional=e/r,ceiling_at_true_R=float(cap),bound_naive=min(1.,float(Fraction(1,20)/rate)),
                net=f('net')/den,over_cap=f('over_cap')/den,nonpositive=f('nonpositive')/den,
                meets_floor=int(floor!=None and rate>=floor)))
    dump('results/vertices.json',exact)
    for name,rows in [('designs',summary),('sensitivity',cuts),('observed',observed)]:table('results/'+name+'.csv',rows)
if __name__=='__main__':compare();replay()
