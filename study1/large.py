"""Certified bracket for large designs. Remove coverage for the upper curve,
restore it on explicit feasible witnesses for a lower curve."""
from protocol import *
from endpoints import tail,covered
from dataclasses import replace
from itertools import groupby

def terms(N,k,u,H,q,C):
    # Increasing p converts the next exchangeable position into a gain.
    # R starts when reviewed gains reach u. Error due to nonpositive net
    # is a subset after p>u+H, decreasing as omissions exceed H.
    if k<0 or k>N:return
    r=e=0
    for p in range(N+1):
        if p>=u and k>=u and k-u<=N-p:r+=C[p-1][u-1]*C[N-p][k-u]
        if p<=u+H or H>q:e=r
        elif 0<=k-p+1+H<=N-p:e-=C[p-1][H]*C[N-p][k-p+1+H]
        assert 0<=e<=r
        if r:yield p,r,e

class Zero:
    def __init__(self,d):
        assert d.m==0
        self.d=d;self.memo={}
        A,a,L,u,q=d.A,d.a,d.L,d.u,d.q
        C=pascal(A)
        self.ends=[];self.edges=[]
        for b in range(min(A,L+q+1)+1):
            t=[[0,0] for p in range(A-b+1)]
            for h in range(max(0,a-A+b),min(b,L,a-u)+1):
                f=C[b][h]
                for p,r,e in terms(A-b,a-h,u,b-h,q,C):
                    x=t[p];x[0]+=f*r;x[1]+=f*e
            self.ends.append(t)
            out=[[0,0]]*(A-b)
            if b>=L:
                f=C[b][L]
                for p,r,e in terms(A-1-b,a-L-1,u,b-L,q,C):
                    out[p]=[f*r,f*e]
            self.edges.append(out)
    def support(self,lam):
        lam=Fraction(lam)
        if lam in self.memo:return self.memo[lam]
        if lam>1:return Vertex(0,0,'0'*self.d.A)
        A=self.d.A;D=self.d.den
        x=lam.denominator*(D+1);y=1-lam.numerator*(D+1)
        best=-1;paths=[];V=[0]*(A+1)
        for b,end in enumerate(self.ends):
            back=[]
            for p,(r,e) in enumerate(end):
                if b:
                    i,j=self.edges[b-1][p]
                    V[p]+=x*j+y*i
                move=p and V[p-1]>V[p]
                if move:V[p]=V[p-1]
                back.append(bool(move))
                val=V[p]+x*e+y*r
                if val>best:best=val;winner=(p,b)
            paths.append(back)
        P,B=winner;p=P;b=B;z=[];r,e=self.ends[b][p]
        while b:
            if paths[b][p]:z.append('+');p-=1
            else:
                b-=1;z.append('-')
                i,j=self.edges[b][p];r+=i;e+=j
        z='0'*(A-P-B)+'+'*p+''.join(reversed(z))
        assert r*y+e*x==best and len(z)==A
        self.memo[lam]=Vertex(r,e,z)
        return self.memo[lam]

def candidates(d):
    # Two endpoint constructions, then a terminal tie count search. The
    # ties eat into the pool of tail gains, but improve minimum coverage.
    A,L,u,q=d.A,d.L,d.u,d.q
    assert covered(d)
    b=L+q+1
    eps=tail(d)
    yield Vertex(d.den,eps,'+'*(A-b)+'-'*b)
    yield Vertex(eps,eps,'-'*b+'+'*(A-b))
    for t in range(max(0,d.m-40),min(A-u-L-2*q-1,d.m+95)+1,5):
        z=('0'*t+'+'*u+'-'*L+'-+'*q+'-').ljust(A,'+')
        # Tight exact r=e by considering g>=u, at h=L before a blocking
        # harm. At the point with H=b'-L unseen harms, P=u+H gains,
        # implying G<=H. Terminal releases all exceed q harms.
        total=0;C=pascal(A)
        for H in range(q+1):
            p=u+H;b0=L+H;s=A-1-b0-t-p;f=C[b0][L]
            for g in range(max(u,d.a-L-1-t-s),min(p,d.a-L-1)+1):
                left=d.a-1-L-g
                k=min(t,left,p+t+H-d.m-g)
                if k<0:continue
                if k>=min(t,left):v=C[t+s][left]
                else:v=sum(C[t][i]*C[s][left-i] for i in range(max(0,left-s),k+1))
                total+=f*C[p][g]*v
        P=A-b-t
        for h in range(L+1):
            for g in range(max(u,d.a-h-t),min(P,d.a-h)+1):
                total+=C[b][h]*C[P][g]*C[t][d.a-h-g]
        yield Vertex(total,total,z)
def run():
    small=0
    for a,x in zip(load('check/brute.json'),load('check/upper.json'),strict=True):
        d=spec(a)
        if d.m:continue
        z=hull(Zero(d));assert [list(v.point()) for v in z]==x['upper'];small+=1
    print(small,'complete zero-coverage checks')
    seen={};summary=[];details={}
    for r in load('inputs/lists.json'):
        if r['group']!='retrieval':continue
        d=spec(r)
        if d in seen:continue
        seen[d]=1
        base=replace(d,m=0)
        z=hull(Zero(base));assert max(v.e for v in z)==direct(d)
        assert z[1].r==z[1].e==direct(d) and z[-1].e==tail(d)
        for v in z:
            c=history_score(base,v.z)
            assert (c['r'],c['e'])==v.point()
        cand=list(candidates(d))
        bad=max(cand[1:],key=lambda v:v.e)
        low=[Vertex(0,0,'0'*d.A),bad,cand[0]]
        audit_vertices(d,low)
        details[d.A]=dict(design=vars(d),den=d.den,upper_no_m=getverts(z),lower_feasible=getverts(low))
        print(d,len(z),'unconditional gap',(direct(d)-bad.e)/d.den,'threshold',float(need(low)),float(need(z)),flush=True)
        for rho in [Fraction(i,100) for i in (5,10,25,50,75,90,95,100)]:
            x=rho*d.den
            hi=at(z,x)[0];lo=at(low,x)[0]
            assert lo<=hi<=min(1,direct(d)/x)
            summary.append(dict(A=d.A,rho=float(rho),lower=float(lo),upper=float(hi),
                  gap=float(hi-lo),naive=min(1,float(direct(d)/x)),lower_cut=float(need(low)),upper_cut=float(need(z))))
    dump('results/large_certificates.json',details)
    table('results/large.csv',summary)
if __name__=='__main__':run()
