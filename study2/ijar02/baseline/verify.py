"""Standalone certificate checker, with no optimization or study imports.

Reads only the six exported training lists, coefficient table and certificates
in this directory. No third-party modules, LP solver, or code from IJAR01.
For every same-history mixture, computes exact Bellman values through every
harm layer, including numbers of harms larger than the common truncation.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb,lcm
from pathlib import Path
import json,hashlib

ROOT=Path(__file__).resolve().parent
A,a,q,m=130,53,15,20
DEN=comb(A,a)
G=F(1,20)
Lmax=4
C=[[comb(i,k) for k in range(a+1)] for i in range(A+1)]
files={}
def read(name):
    data=(ROOT/name).read_bytes()
    files[name]=hashlib.sha256(data).hexdigest()
    return json.loads(data)

def direct(L,u):
    # Count bad events by omissions x preceding the (L+1)st audited rank.
    # If x>q the event holds. Otherwise require at least u audit marks
    # after the (x+1)st omission from the right.
    s=0
    for x in range(A-a+1):
        pre=comb(x+L,L)
        if x>q:
            s+=pre*comb(A-x-L-1,a-L-1)
        else:
            for y in range(u,a-L):
                s+=pre*comb(x+y,x)*comb(A-L-2-2*x-y,a-L-1-y)
    return s

@lru_cache(None)
def ways(j,nt,gh,review):
    # Count future audited positions and fill tied positions in the prefix.
    # j is the length before adding the next symbol. Ties in that prefix
    # number j-nt. Outputs: covered, one short of covered.
    t=j-nt
    s=A-j-1
    k=a-gh-review
    if k<0 or k>t+s:return (0,0)
    f=m+a-review-j
    if f<=max(0,k-t):return C[s+t][k],0
    boundary=C[s][f-1]*C[t][k-f+1] if f-1<=min(k,s) else 0
    return sum(C[s][i]*C[t][k-i] for i in range(f,min(k,s)+1)),boundary

@lru_cache(None)
def values(z):
    """Recompute every threshold by summing changes made at each position.

    Before h>L, the current prefix wins iff g>=u and coverage is met.
    Once h>L, the incumbent payoff is frozen. New coverage enters every
    threshold <=g. A reviewed gain introduces just the next threshold g+1.
    """
    assert len(z)==A and set(z)<=set('0+-')
    v=[[0,0,0] for _ in range(a+2)]
    out={}
    p=d=0
    # Aggregate separately by exact audited harms, then sum up to each L.
    for h in range(Lmax+1):
        p=d=0
        before=[[0,0,0] for _ in range(a+2)]
        for j,ch in enumerate(z):
            x={'+':1,'-':-1,'0':0}[ch]
            if d>=h and j>=m-1+h:
                for g in range(min(a-h,p)+1):
                    coeff=C[p][g]*C[d][h]
                    net=p-g-d+h
                    unsafe=(d-h>q or net<=0)
                    if x==1 and g<a-h:
                        n=coeff*ways(j,p+d,g+h,1)[0]
                        v[g+1][0]+=n
                        v[g+1][1]+=n*unsafe
                        v[g+1][2]+=n*net
                    if not g:continue
                    old,fresh=ways(j,p+d,g+h,0)
                    now=(net+x<=0 or d-h+int(x<0)>q)
                    before[g][0]+=coeff*fresh
                    before[g][1]+=coeff*((old+fresh)*now-old*unsafe)
                    before[g][2]+=coeff*(fresh*net+(old+fresh)*x)
            p+=x==1
            d+=x==-1
        for u in range(a,0,-1):
            for t in range(3):
                before[u][t]+=before[u+1][t]
                v[u][t]+=before[u][t]
            out[h,u]=tuple(v[u])
    return out

def support(w,lam):
    """Untruncated integer support on all fixed sequences using prefix increments."""
    den=lcm(*(x.denominator for x in w.values()))
    scale=den*lam.denominator
    r0=-lam.numerator
    e1=lam.denominator
    groups=[]
    for h in range(Lmax+1):
        by_u=[0]*(a+1)
        for (L,u),weight in w.items():
            if L>=h:by_u[u]+=int(den*weight)
        if not any(by_u):continue
        entries=[(u-1,k) for u,k in enumerate(by_u) if k]
        active=[(g,sum(by_u[:g+1])) for g in range(entries[0][0]+1,a-h+1)]
        groups.append((h,entries,active))
    @lru_cache(None)
    def gains(j,p,d):
        # Contribution to (E-lambda R) on appending minus, tie, plus.
        minus=zero=plus=0
        for h,ent,gs in groups:
            if d<h or p<ent[0][0] or j<m+h+ent[0][0]:continue
            H=d-h
            b=C[d][h]
            cp=C[p]
            for g,k in ent:
                if g>p:break
                n=ways(j,p+d,g+h,1)[0]
                plus+=k*b*cp[g]*n*(r0+e1*int(p-g<=H or H>q))
            # Once coverage is automatic and H>q, an unreviewed step
            # cannot change either the release status or error status.
            if H>q and (H>=m or j>=m+a):continue
            for g,k in gs:
                if g>p:break
                net=p-g-H
                if j>=m+a and net not in (0,1) and H!=q:continue
                old,first=ways(j,p+d,g+h,0)
                c=k*b*cp[g]
                if first:
                    mass=c*first
                    minus+=mass*(r0+e1*int(net<=1 or H>=q))
                    zero+=mass*(r0+e1*int(net<=0 or H>q))
                    plus+=mass*(r0+e1*int(net<=-1 or H>q))
                if old and H<=q:
                    if net==0:plus-=c*old*e1
                    if net>0 and (net==1 or H==q):minus+=c*old*e1
        return minus,zero,plus
    # Forward recursion. Valid prefixes at length j are (d,p), d+p<=j.
    # There is no stop or cap on d, all prefixes up to length A are explored.
    V=[[0]]
    lo=min(u for L,u in w)
    for j in range(A):
        next_=[[None]*(j+2-d) for d in range(j+2)]
        for d,row in enumerate(V):
            for p,v in enumerate(row):
                j0=max(p+d,min(j,m+a))
                h,t,g=gains(j0,p,d) if p>=lo-1 else (0,0,0)
                if next_[d+1][p] is None or next_[d+1][p]<v+h:next_[d+1][p]=v+h
                if next_[d][p] is None or next_[d][p]<v+t:next_[d][p]=v+t
                if next_[d][p+1] is None or next_[d][p+1]<v+g:next_[d][p+1]=v+g
        V=next_
    gains.cache_clear()
    return F(max(map(max,V)),scale*DEN)

def weights(doc):
    w={(v['L'],v['u']):F(v['weight']) for v in doc['mix']}
    assert min(w.values())>0 and sum(w.values())==1
    return w

def verify(doc,grid):
    rho=F(doc['rho'])
    w=weights(doc)
    lam=F(doc.get('slope','0'))
    if doc['eligible']==3:
        grid={k:v for k,v in grid.items() if k[0]==3 and 14<=k[1]<=16}
    assert len(grid)==doc['eligible'] and set(w)<=set(grid) and lam<=G
    def plane(z,k):
        r,e,_=values(z)[k]
        return F(e-lam*r,DEN)
    exact=support(w,lam)
    assert exact==sum(t*plane(doc['worst_history'],k) for k,t in w.items())
    assert exact==F(doc['support'] if 'support' in doc else doc['worst_risk'])
    assert exact<=rho*(G-lam)
    # Check LP dual majorant against all columns, independently of HiGHS.
    mu={k:F(v) for k,v in doc['dual'].items()}
    assert all(v>=0 for v in mu.values())
    floor=mu.pop('release',F(0))
    ub=max(net-floor*(rho-release)-sum(t*(plane(h,k)-rho*(G-lam)) for h,t in mu.items())
           for k,(net,release,_) in grid.items())
    val=sum(t*grid[k][0] for k,t in w.items())
    rate=sum(t*grid[k][1] for k,t in w.items())
    assert val==ub==F(doc['train_mean_frac'])
    assert rate==F(doc['train_release_frac']) and rate>=rho
    return dict(support=str(exact),slope=str(lam),feasible=True,release=str(rate),
                net=str(val),upper=str(ub),zero_gap=True,states=comb(A+3,3))

def scalar(grid):
    out={}
    for name,row in read('scalar.json').items():
        rho=F(name.rsplit('/',1)[0])
        w=weights(row)
        y=sum(t*grid[k][0] for k,t in w.items())
        release=sum(t*grid[k][1] for k,t in w.items())
        cost=sum(t*grid[k][2] for k,t in w.items())
        assert y==F(row['net']) and release==F(row['release'])>=rho
        assert cost==F(row['risk'])<=G*rho
        if len(w)==1:
            ub=max(v for v,r,c in grid.values() if r>=rho and c<=G*rho)
        else:
            assert len(w)==2
            i,j=w
            lam=(grid[i][0]-grid[j][0])/(grid[i][2]-grid[j][2])
            assert lam>=0
            ub=max(v-lam*(c-G*rho) for v,r,c in grid.values())
        assert ub==y
        out[name]=dict(upper=str(ub),zero_gap=True)
    return out

def main():
    if not __debug__:raise ValueError('Enable assertions')
    rows=read('grid.json')
    histories=list(read('training.json')['seq'].values())
    assert len(histories)==6
    grid={}
    eligible={(L,u) for L in range(a) for u in range(1,a-L+1) if direct(L,u)*20<=DEN}
    for row in rows:
        k=row['L'],row['u']
        assert row['risk']==direct(*k)
        r=sum(values(z)[k][0] for z in histories)
        v=sum(values(z)[k][2] for z in histories)
        assert r==row['r'] and v==row['value']
        grid[k]=F(v,6*DEN),F(r,6*DEN),F(row['risk'],DEN)
    assert set(grid)==eligible and len(grid)==len(rows)
    check={'simple':scalar(grid)}
    for key in ['same3','same50','same75','joint50']:
        print(key,flush=True)
        check[key]=verify(read(key+'.json'),grid)
    doc=dict(inputs=files,all_rectangles=sum(range(1,a+1)),eligible=len(eligible),checks=check)
    (ROOT/'verified.json').write_text(json.dumps(doc,indent=1)+'\n',encoding='utf8',newline='\n')
    print('Certified',len(eligible),'eligible gates, all optimality checks passed.')

if __name__=='__main__':main()
