"""Validate the common-function trial cutoffs without an LP solver."""
from pathlib import Path
from fractions import Fraction as Q
import csv,json
from math import comb
from functools import lru_cache
def load(x):return json.loads(Path(x).read_bytes())
@lru_cache(None)
def null(t,mode):
    assert t%2==0
    b=t//2
    out=[]
    # Reconstruct from two point distributions on {i,j}, not the optimizer.
    for i in range(b+1):
        if i==b:
            out.append((1,[int(j>=i) for j in range(t+1)]))
            continue
        for j in range(b+1,t+1):
            if mode=='mean':
                row=[0 if v<i else j-b if v<j else j-i for v in range(t+1)]
                out.append((j-i,row))
            else:
                n=j-i
                pmf=[comb(n,z)*(b-i)**z*(j-b)**(n-z) for z in range(n+1)]
                assert sum(pmf)==n**n
                out.append((n**n,[sum(pmf[:max(0,z-i+1)]) for z in range(t+1)]))
    if mode=='mean':out.insert(0,out.pop())
    return out

def alt(N,k,s):
    d=comb(N,k)
    rows=[]
    for M in range(s,N+1):
        pmf=[0]*(N-k+1)
        for i in range(max(s,M-(N-k)),min(M,k)+1):pmf[M-i]=comb(M,i)*comb(N-M,k-i)
        rows.append((d,[sum(pmf[:v+1]) for v in range(len(pmf))]))
    return rows
def certs():
    saved=load('results/finite.json')
    got=set()
    for item in saved:
        N,k,s=(item[key] for key in ('N','k','s'))
        mode=item['family'];assert item['rho']=='1/2'
        a=alt(N,k,s);b=null(N-k,mode);w=item['w']
        assert min(w)>=0 and len(w)==N-k+1
        ratio=lambda x:Q(sum(h*j for h,j in zip(w,x[1],strict=True)),x[0])
        hi=max(map(ratio,a));lo=min(map(ratio,b));assert lo>0
        assert hi==Q(item['hi']) and lo==Q(item['lo']) and hi/lo==Q(item['upper'])
        # The pooled LP omits totals greater than s+t, which are dominated
        # componentwise. Keep all totals for the primal check and pad prices.
        x,y=item['a']+[0]*(k-s),item['b']
        assert len(a)==len(x) and len(b)==len(y) and min(x+y)>=0 and sum(x)>0 and sum(y)>0
        def price(rows,v,j):
            return sum(Q(n*c[j],d) for n,(d,c) in zip(v,rows,strict=True) if n)/sum(v)
        lb=min(price(a,x,j)/bot for j in range(len(w)) if (bot:=price(b,y,j)))
        assert lb==Q(item['lower'])<=hi/lo
        got.add((N,k,s,mode,hi/lo<=Q(1,20),lb>Q(1,20)))
    with open('results/critical.csv',encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==10
    for row in rows:
        N,k,t=[int(row[z]) for z in ['N','k','t']]
        assert t==N-k
        for key,mode in [('pb','independent'),('moment','mean')]:
            v=int(row[key])
            if v<=k:assert (N,k,v,mode,True,False) in got
            if v>1:
                n=v-1
                den,cdf=alt(N,k,n)[t//2]
                assert 20*cdf[t//2]>den or (N,k,n,mode,False,True) in got
    print('Independent common-step bounds, prices and critical counts passed.',len(got))
if __name__=='__main__':
    assert __debug__;certs()
