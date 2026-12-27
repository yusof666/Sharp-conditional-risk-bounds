"""Exact support oracle for (release, unsafe release) for a widest rectangle.
All arithmetic that chooses a history or certifies a bound is integer.
The history is picked once. It cannot react to the sampled labels.
"""
from fractions import Fraction
from functools import lru_cache
from math import comb
from typing import NamedTuple
from dataclasses import dataclass

@dataclass(frozen=True)
class Design:
    A:int
    a:int
    L:int
    u:int
    q:int
    m:int
    def __post_init__(self):
        assert 0<self.a<self.A and 0<=self.L<self.a and 1<=self.u<=self.a-self.L
        assert self.q>=0 and 0<=self.m<=self.A-self.a
    @property
    def den(self):return comb(self.A,self.a)
    @property
    def n(self):return self.A-self.a

class Vertex(NamedTuple):
    r:int
    e:int
    z:str
    def point(self):return self.r,self.e

@lru_cache(None)
def pascal(A):
    return tuple(tuple(comb(j,i) for i in range(j+1)) for j in range(A+1))

def hazards(d):
    """Return independent terminal and next-harm edge coefficients.
    Each row lists edges (p,t)->(p,t) in next harm layer.
    Index p*(A+1)+t.  p gains, t ties, b harms have appeared.
    """
    A,a,L,u,q,m=d.A,d.a,d.L,d.u,d.q,d.m
    cap=min(A,L+q+1)
    C=pascal(A)
    terms=[];edges=[];k=a-L-1
    for b in range(cap+1):
        end=[];block=[]
        for p in range(A-b+1):
            t=A-b-p
            r=e=0
            for h in range(max(0,a-p-t),min(b,L,a-u)+1):
                H=b-h
                for g in range(max(u,a-h-t),min(a-h,p)+1):
                    w=C[b][h]*C[p][g]*C[t][a-g-h]
                    r+=w
                    if H>q or p-g<=H:e+=w
            end.append((p*(A+1)+t,r,e))
            if b==cap:continue
            if b<L or p<u or k<u:continue
            f=C[b][L];H=b-L
            j0=max(p+b,m+L+u);j1=min(A,m+a-1)
            for j in range(j0,j1):
                t=j-p-b;s=A-j-1
                r=e=0
                for g in range(max(u,k-t-s),min(k,p,j-m-L)+1):
                    lo=max(0,k-g-s)
                    hi=min(k-g,t,j-m-L-g)
                    if lo>hi:continue
                    if hi==min(k-g,t):
                        w=C[t+s][k-g]
                    else:
                        w=0;ct=C[t];cs=C[s]
                        for i in range(lo,hi+1):w+=ct[i]*cs[k-g-i]
                    w*=C[p][g]*f
                    r+=w
                    if p-g<=H:e+=w
                if r:block.append((p*(A+1)+t,r,e))
            # Past this point the minimum coverage is automatic.
            if max(j0,j1)<A:
                s=A-p-b-1
                r=e=0
                for g in range(max(u,k-s),min(k,p)+1):
                    w=C[p][g]*f*C[s][k-g]
                    r+=w
                    if p-g<=H:e+=w
                if r:
                    block.extend((p*(A+1)+j-p-b,r,e) for j in range(max(j0,j1),A))
        terms.append(end);edges.append(block)
    return terms,edges

def history_score(d,z):
    """Separate integer calculation with the direct stopping event on a list."""
    A,a,L,u,q,m=d.A,d.a,d.L,d.u,d.q,d.m
    assert len(z)==A and set(z)<=set('+-0') and m<=A-a
    p=b=t=0;C=pascal(A)
    R=E=net=changed=over=nonpos=gain=harm=both=0
    for j,mark in enumerate(z+'!',0):
        if mark in '-!' and p>=u:
            last=mark=='!'
            s=0 if last else A-j-1
            for h in range(0 if last else L,min(b,L)+1):
                H=b-h;left=a-h-int(not last)
                for g in range(max(u,left-t-s),min(p,left,j-m-h)+1):
                    G=p-g;f=C[p][g]*C[b][h]
                    for i in range(max(0,left-g-s),min(t,left-g,j-m-h-g)+1):
                        w=f*C[t][i]*C[s][left-g-i]
                        R+=w;gain+=w*G;harm+=w*H;net+=w*(G-H);changed+=w*(j-g-h-i)
                        if G<=H:nonpos+=w
                        if H>q:over+=w
                        if G<=H or H>q:E+=w
                        if G<=H and H>q:both+=w
        p+=mark=='+';b+=mark=='-';t+=mark=='0'
    assert E==nonpos+over-both and net==gain-harm and 0<=E<=R<=d.den
    return dict(r=R,e=E,net=net,changed=changed,over=over,nonpos=nonpos,both=both,gain=gain,harm=harm)

class Oracle:
    def __init__(self,d):
        self.d=d
        self.terms,self.edges=hazards(d)
        self.memo={}
    def support(self,lam=0):
        lam=Fraction(lam)
        if lam in self.memo:return self.memo[lam]
        if lam>1:return Vertex(0,0,'0'*self.d.A)
        # Maximize den(lam)*E-num(lam)*R, then R. One integer objective.
        A=self.d.A;stride=A+1;scale=self.d.den+1
        x=scale*lam.denominator;y=1-scale*lam.numerator
        V=[0]*(stride*stride)
        back=[];best=-1
        for b,terms in enumerate(self.terms):
            N=A-b
            if b:
                for i,r,e in self.edges[b-1]:V[i]+=e*x+r*y
            B=bytearray(len(V))
            # Here V[i] represents a path ending in a harm, or the empty source layer.
            for p in range(N+1):
                base=p*stride
                if p and V[base-stride]>V[base]:
                    V[base]=V[base-stride];B[base]=1
                for i in range(base+1,base+N-p+1):
                    v=V[i]
                    if p and V[i-stride]>v:
                        v=V[i-stride];V[i]=v;B[i]=1
                    if V[i-1]>v:
                        V[i]=V[i-1];B[i]=2
            back.append(B)
            for i,r,e in terms:
                v=V[i]+e*x+r*y
                if v>best:best=v;win=(b,i)
        b,i=win;path=[]
        while b>0:
            k=back[b][i]
            if k==1:i-=stride;path.append('+')
            elif k==2:i-=1;path.append('0')
            else:b-=1;path.append('-')
        p,t=divmod(i,stride)
        z='+'*p+'0'*t+''.join(reversed(path))
        score=history_score(self.d,z)
        v=Vertex(score['r'],score['e'],z)
        assert v.r*y+v.e*x==best
        self.memo[lam]=v
        return v
    def edges_at(self,target):
        """Sharp concave envelope at a release COUNT (possibly fractional).
        Return a supporting slope and both extreme witnesses.
        """
        D=self.d.den
        assert 0<target<=D
        left=self.support(2);right=self.support(-D-1)
        assert right.r==D
        if target==D:return right,right,Fraction(-D-1)
        while left.r<right.r:
            s=Fraction(right.e-left.e,right.r-left.r)
            mid=self.support(s)
            gap=(mid.e-left.e)*s.denominator-(mid.r-left.r)*s.numerator
            assert gap>=0
            if not gap:return left,right,s
            assert left.r<mid.r<right.r
            if mid.r==target:return mid,mid,s
            if mid.r>target:right=mid
            else:left=mid
        raise AssertionError('Invalid bracket')
    def bound(self,rho):
        target=Fraction(rho)*self.d.den
        lo,hi,s=self.edges_at(target)
        upper=Fraction(lo.e)+s*(target-lo.r)
        assert 0<=upper<=target
        return upper/target,lo,hi,s
    def threshold(self,gamma):
        """Smallest sufficient release floor under the mixture interpretation.
        Zero means all positive rates qualify. None means infeasible."""
        D=self.d.den;gamma=Fraction(gamma)
        assert 0<gamma<1
        v=self.support(gamma)
        if v.e<=gamma*v.r:return Fraction(),v,v,gamma
        right=self.support(-D-1)
        if right.e>gamma*D:return None,v,right,None
        if right.e==gamma*D:return Fraction(1),right,right,Fraction(-D-1)
        left=v
        while True:
            s=Fraction(right.e-left.e,right.r-left.r)
            assert s<gamma
            mid=self.support(s)
            if mid.e-left.e==s*(mid.r-left.r):
                return Fraction(left.e-s*left.r,gamma-s)/D,left,right,s
            assert left.r<mid.r<right.r
            if mid.e>=gamma*mid.r:left=mid
            else:right=mid

if __name__=='__main__':
    import time
    for A,L,u in [(110,7,25),(160,2,11),(130,4,16),(100,9,27)]:
        t=time.time();d=Design(A,53,L,u,15,20);o=Oracle(d);v=o.support()
        print(A,'E,R',v.e/d.den,v.r/d.den,'R1',o.support(-d.den-1).e/d.den,'theta',float(o.threshold(Fraction(1,20))[0] or 0),flush=True)
        print('runtime',time.time()-t,len(o.memo),flush=True)
