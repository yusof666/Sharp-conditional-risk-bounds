"""Closed-form boundary checks, a conditional-risk separation and stronger scalar baseline."""
from protocol import *
from dataclasses import replace

def tail(d):
    B=d.L+d.q+1
    return sum(comb(B,k)*comb(d.A-B,d.a-k) for k in range(d.L+1))
def covered(d):
    B=d.L+d.q+1
    return (d.a>=d.u+B and d.A-B+d.L+1>=d.a+d.m and d.n+d.u-d.a>d.q)
def endpoint(d):
    assert covered(d)
    B=d.L+d.q+1;e=tail(d)
    for R,z in [(e,'-'*B+'+'*(d.A-B)),(d.den,'+'*(d.A-B)+'-'*B)]:
        s=history_score(d,z)
        assert s['r']==R and s['e']==e
    return e
def zero(d):
    assert d.m==0
    Q=min(d.q,(d.n-1)//2)
    z=('+'*d.u+'-'*d.L+'-+'*Q+'-').ljust(d.A,'+')
    c=history_score(d,z)
    assert c['e']==c['r']==direct(d)
def main():
    matched=zero_cases=equality=0
    for p,x in zip(load('check/brute.json'),load('check/upper.json'),strict=True):
        d=spec(p)
        if covered(d):
            assert endpoint(d)==x['upper'][-1][1];matched+=1
        if d.m==0:zero(d);zero_cases+=1
        gamma=Fraction(x['upper'][-1][1],d.den)
        if 0<gamma<1:
            z=[Vertex(r,e,'') for r,e in x['upper']]
            assert Oracle(d).threshold(gamma)[0]==need(z,gamma)
            equality+=1
    result={}
    for name,d in cases().items():
        v=load('results/vertices.json')[name]['vertices']
        t=endpoint(d)
        assert v[-1]['E']==t and v[-1]['R']==d.den
        zero(replace(d,m=0))
        result[name]=dict(harm_tail_numerator=t,den=d.den,prob=t/d.den)
    scalar=[]
    for key in ('previous','resize'):
        base=cases()[key]
        for L in range(base.L+1):
            v=replace(base,L=L)
            u=next((u for u in range(1,v.a-L+1) if 40*direct(replace(v,u=u))<=v.den),None)
            probe=u-1 if u else v.a-L
            worst=Oracle(replace(v,u=probe)).support()
            assert 40*worst.e>v.den
            scalar.append(dict(design=key,L=L,min_u=u,rejected_u=probe,witness=worst.z,
                    E=worst.e,R=worst.r,den=v.den))
        larger=replace(base,L=base.L+1,u=base.a-base.L-1)
        assert direct(larger)*20>larger.den
    summary=dict(endpoints=matched,no_coverage=zero_cases,equalities=equality)
    print(summary)
    dump('results/endpoints.json',dict(small=summary,real=result,scalar=scalar))
if __name__=='__main__':main()
