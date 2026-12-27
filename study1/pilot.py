"""Exploratory cost scenarios for a separate i.i.d. pilot of the fixed (3,14) gate.
No transfer claim. No optional stopping or selection among policies.
"""
from protocol import *
from fractions import Fraction as Q

def critical(n,null):
    x,y=null.numerator,null.denominator
    cost=y**n
    s=0
    for i in range(n,-1,-1):
        prev=s
        s+=comb(n,i)*x**i*(y-x)**(n-i)
        if 20*s>cost:
            assert 20*prev<=cost
            return i+1,Q(prev,cost)
    raise AssertionError()

def power(n,k,p):
    if k>n:return 0.
    x=float(p)
    from math import fsum
    return fsum(comb(n,i)*x**i*(1-x)**(n-i) for i in range(k,n+1))

def run():
    d=Design(130,53,3,14,15,20);D=d.den
    counts=load('fresh/results/counts.json')
    rates={k:Q(rec['exact']['r'],D) for k,rec in sorted(counts.items())}
    p=min(rates.values());rates['equal']=sum(rates.values())/4
    report=[];checks=[]
    for null in (Q(1,2),Q(3,5)):
        found=False
        for n in range(1,401):
            k,alpha=critical(n,null)
            assert abs(float(alpha)-power(n,k,null))<1e-12
            powers={name:power(n,k,x) for name,x in rates.items()}
            first=False
            if not found and min(powers.values())>=.8:
                found=first=True
                assert min(powers.values())>.8000000001
                checks.append((str(null),n,k))
            if first or n in [4,5,10,20,50,100,250,400]:
                report.append(dict(pilot_null=float(null),batches=n,critical=k,cost=53*n,
                                   attained=float(alpha),first80=int(first),**powers))
        assert found
        # Independent exact comparison just around the power cutoff and at all
        # earlier sample sizes. The weakest release rate is least powerful.
        _,stop,k0=checks[-1]
        for n in range(1,stop+1):
            k,_=critical(n,null)
            x,y=p.numerator,p.denominator
            num=sum(comb(n,i)*x**i*(y-x)**(n-i) for i in range(k,n+1))
            assert (5*num>=4*y**n)==(n==stop)
        print(checks[-1])
    table('results/pilot.csv',report)
if __name__=='__main__':
    assert __debug__;run()
