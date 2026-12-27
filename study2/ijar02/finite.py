"""Finite split: observations on a pilot sampled without replacement.
Risk concerns the unobserved Bernoulli MEANS of the complementary block.
Only optimization uses floats. All upper bounds and counterexamples are rational.
"""
from fractions import Fraction as Q
from math import comb, ceil, floor
from pathlib import Path
from functools import lru_cache
import sys, csv, json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'dep'))
import numpy as np
from scipy.optimize import linprog

def save(p,x):
    Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def table(p,rows):
    with open(p,'w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()),lineterminator='\n')
        w.writeheader();w.writerows(rows)

@lru_cache(None)
def nulls(t,rho):
    """All extremal target laws when sum p_i=t*rho.
    j certain successes, l equal free coordinates, remaining coordinates zero.
    Store CDFs as integer numerator vectors and their common denominators.
    """
    b=t*rho;out=[]
    for j in range(floor(b)+1):
        if j==b:
            out.append((1,[int(i>=j) for i in range(t+1)]));continue
        for l in range(floor(b-j)+1,t-j+1):
            p=(b-j)/l
            assert 0<p<1
            x,y=p.numerator,p.denominator
            c=[];mass=0
            for i in range(t+1):
                a=i-j
                if 0<=a<=l:mass+=comb(l,a)*x**a*(y-x)**(l-a)
                c.append(mass)
            assert c[-1]==y**l
            out.append((c[-1],c))
    return out
def alt(N,k,s):
    """Hypergeometric joint probability of S>=s and J<=j over all totals."""
    t=N-k
    out=[]
    for M in range(s,s+t+1):
        v=0;row=[]
        for j in range(t+1):
            if s<=M-j<=k:v+=comb(t,j)*comb(k,M-j)
            row.append(v)
        out.append((comb(N,M),row))
    return out
def meanlaw(t,rho):
    b=t*rho;out=[]
    if b.denominator==1:out.append((1,[int(j>=b) for j in range(t+1)]))
    for i in range(ceil(b)):
        for j in range(floor(b)+1,t+1):
            w=(j-b)/(j-i);a,d=w.numerator,w.denominator
            out.append((d,[0 if l<i else a if l<j else d for l in range(t+1)]))
    return out
def matrix(Y):
    return np.array([[v/d for v in row] for d,row in Y],dtype=float)
def ratio(row,w):
    d,c=row
    return Q(sum(v*z for v,z in zip(c,w)),d)
def exact_check(N,k,s,rho,w,relax=False):
    assert 1<=s<=k and all(x>=0 and isinstance(x,int) for x in w)
    assert len(w)==N-k+1
    a=alt(N,k,s)
    b=(meanlaw if relax else nulls)(N-k,rho)
    hi=max(ratio(y,w) for y in a)
    lo=min(ratio(y,w) for y in b)
    assert lo>0
    return hi/lo,hi,lo
def proof(N,k,s,rho=Q(1,2),relax=False):
    """Optimize a decreasing nonnegative f represented by nonnegative steps.
    Recover a rigorous (potentially not optimal) certificate by integer rounding."""
    a=alt(N,k,s)
    b=(meanlaw if relax else nulls)(N-k,rho)
    v,u=matrix(a),matrix(b)
    # Minimize upper exposure at unit lower signal.
    M=np.vstack((np.column_stack((v,-np.ones(len(v)))),np.column_stack((-u,np.zeros(len(u))))))
    sol=linprog([0]*(N-k+1)+[1],A_ub=M,b_ub=np.r_[np.zeros(len(v)),-np.ones(len(u))],
                   method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
    assert sol.success,sol.message
    w=[max(0,round(x*10**8)) for x in sol.x[:-1]]
    upper,hi,lo=exact_check(N,k,s,rho,w,relax)
    # Construct a dual lower bound for this test family. Nonsigned step coordinates:
    # a mixture of alt rows must dominate the weighted null mixture componentwise.
    y=-sol.ineqlin.marginals
    m=[max(0,round(x*10**10)) for x in y[:len(a)]]
    n=[max(0,round(x*10**10)) for x in y[len(a):]]
    assert sum(m)>0 and sum(n)>0
    # A little mass on the row M=s ensures positivity even at the leftmost column.
    m[0]+=1
    def avg(L,w,i):return sum(Q(vals[i]*k,d) for (d,vals),k in zip(L,w) if k)/sum(w)
    lower=min(avg(a,m,i)/den for i in range(N-k+1) if (den:=avg(b,n,i))>0)
    assert 0<=lower<=upper
    return dict(N=N,k=k,s=s,rho=str(rho),family='mean' if relax else 'independent',
          w=w,hi=str(hi),lo=str(lo),upper=str(upper),upper_float=float(upper),
          a=m,b=n,lower=str(lower),lower_float=float(lower))
def binary(N,k,s,rho):
    # Realizable deterministic histories with J/t <= rho. This is the weak null.
    J=floor((N-k)*rho)
    return Q(alt(N,k,s)[J][1][J],comb(N,s+J))
def bincrit(k,rho,alpha):
    a,b=rho.numerator,rho.denominator
    mass=0
    for s in range(k,-1,-1):
        mass+=comb(k,s)*a**s*(b-a)**(k-s)
        if mass>alpha*b**k:return s+1
    raise AssertionError
def thresholds(N,k,rho=Q(1,2),alpha=Q(1,20)):
    t=N-k;f=bincrit(k,rho,alpha)
    inc=next((s for s in range(1,k+1) if binary(N,k,s,rho)<=alpha),k+1)
    out=dict(N=N,k=k,t=t,floor=str(rho),alpha=str(alpha),iid=f,
         false_iid=float(binary(N,k,f,rho)) if f<=k else 0,binary_lower_threshold=inc)
    certs=[]
    for relax,col in [(False,'pb'),(True,'moment')]:
        for s in range(inc,k+1):
            rec=proof(N,k,s,rho,relax);certs.append(rec)
            if Q(rec['upper'])<=alpha:
                out[col]=s;out[col+'_bound']=rec['upper_float'];break
            assert Q(rec['lower'])>alpha
        else:out[col]=k+1;out[col+'_bound']=0.
    assert out['pb']<=out['moment']
    return out,certs

def main():
    grid=[];cert=[]
    for N,k in [(60,k) for k in [10,20,30,40,50]] + [(12,8),(20,10),(40,20),(80,40),(100,50)]:
        a,c=thresholds(N,k);grid.append(a);cert+=c
        print(a,flush=True)
    table('results/critical.csv',grid)
    save('results/finite.json',cert)
if __name__=='__main__':main()
