"""Anytime upper limit on the realized number of bad releases. No lower rate assumption.
A single strategy (or predictable sequence) is monitored with fresh conditional uniform audits.
All boundary comparisons are checked as integers. The reported numbers are design scenarios.
"""
from protocol import *
from math import ceil, log, exp
from fractions import Fraction as Q

scale=10**8
bets=(1,2,4,8,16,32)
den=16*scale
delta=Q(1,20)
def factors(z,method):
    D=z[-1].r
    if method=='constant':s=Q(0);b=Q(max(i.e for i in z),D)
    elif method=='support':
        _,s,l,h=at(z,Q(9*D,10))
        b=(l.e-s*l.r)/D
    else:raise ValueError(method)
    c=b+s
    assert all(v.e<=b*D+s*v.r for v in z)
    # Round costs upwards at both binary values of the release indicator.
    v0=ceil(b*scale);v1=ceil(c*scale)
    vect=[]
    for k in bets:
        u,v,w=den-k*v0,den-k*v1,den+k*(scale-v1)
        assert 0<u and 0<v<w
        for x in z:assert u*(D-x.r)+v*(x.r-x.e)+w*x.e<=D*den
        vect.append((u,v,w))
    return vect
def upper(N,R,vect):
    """Largest still-compatible misrelease count at this time. -1 if the
    observed releases alone imply a boundary crossing even at zero errors."""
    assert 0<=R<=N
    base=len(vect)*delta.denominator*den**N
    def crosses(h):
        return delta.numerator*sum(u**(N-R)*v**(R-h)*w**h for u,v,w in vect)>=base
    t=log(len(vect)/float(delta))
    def approx(h):
        x=[(N-R)*log(u/den)+(R-h)*log(v/den)+h*log(w/den) for u,v,w in vect]
        m=max(x)
        return m+log(sum(exp(j-m) for j in x))>=t
    lo=-1;hi=R+1
    while hi>lo+1:
        p=(lo+hi)//2
        if approx(p):hi=p
        else:lo=p
    while lo>=0 and crosses(lo):lo-=1
    while lo<R and not crosses(lo+1):lo+=1
    return lo

def adversary(z,vect,N):
    """Maximal probability of any crossing by time N under an adversary
    seeing the full past and choosing an arbitrary history before each audit.
    Exact backward recursion including absorption. For synthetic checks only."""
    D=z[-1].r;future={}
    for n in range(N,-1,-1):
        curr={};cost=len(vect)*delta.denominator*den**n
        for r in range(n+1):
            for e in range(r+1):
                if delta.numerator*sum(u**(n-r)*v**(r-e)*w**e for u,v,w in vect)>=cost:
                    curr[r,e]=D**(N-n);continue
                if n==N:curr[r,e]=0;continue
                x,y,t=future[r,e],future[r+1,e],future[r+1,e+1]
                assert t>=y
                curr[r,e]=max(x*(D-h.r)+y*(h.r-h.e)+t*h.e for h in z)
        future=curr
    p=Q(future[0,0],D**N)
    assert p<=delta
    return p

def run():
    points=load('results/vertices.json')
    stats=[];profiles={}
    for key,rec in points.items():
        z=[Vertex(x['R'],x['E'],x['history']) for x in rec['vertices']]
        profiles[key]={}
        for method in ['constant','support']:
            v=factors(z,method)
            profiles[key][method]=dict(factors=v,cross_45=str(adversary(z,v,45)))
            print(key,method,'worst crossing through 45 batches',round(float(Q(profiles[key][method]['cross_45'])),6),flush=True)
            for N in [100,500,1000,2500,5000,10000]:
                for j in [50,75,90,95,100]:
                    r=N*j//100
                    h=upper(N,r,v)
                    stats.append(dict(policy=key,method=method,batches=N,releases=r,share=j/100,
                        limit=h,fraction=h/r if h>=0 else None,under_5=int(0<=20*h<=r)))
    dump('results/stream_proof.json',dict(scale=scale,mixture_numerators=bets,
             bet_denominator=16,factor_denominator=den,delta=str(delta),checks=profiles))
    table('results/stream.csv',stats)
if __name__=='__main__':run()
