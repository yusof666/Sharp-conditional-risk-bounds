"""Construct a two-interval upper bound and an exploratory four-gate policy.

Uses only Python's standard library plus the existing verify.py arithmetic.
The search is over old training histories, never evaluation records.
"""
from fractions import Fraction as F
from pathlib import Path
import json

from verify import DEN, G, values, support

ROOT=Path(__file__).resolve().parent
H=F(1,2)
def read(name):
    return json.loads((ROOT/name).read_bytes())

def linear(rows,b):
    a=[[F(x) for x in r]+[F(v)] for r,v in zip(rows,b,strict=True)]
    for i in range(len(b)):
        j=next(j for j in range(i,len(b)) if a[j][i])
        a[j],a[i]=a[i],a[j]
        a[i]=[x/a[i][i] for x in a[i]]
        for j in range(len(b)):
            if j!=i:
                a[j]=[x-a[j][i]*y for x,y in zip(a[j],a[i])]
    return [r[-1] for r in a]

def component(z,k,t):
    r,e,_=values(z)[k]
    return F(e-t*r,DEN)-H*(G-t)

def net(w,v):
    return sum(w[k]*v[k] for k in w)

def build():
    grid=read('grid.json')
    v={(x["L"],x["u"]):F(x["value"],6*DEN) for x in grid}
    r={(x["L"],x["u"]):F(x["r"],6*DEN) for x in grid}
    cols=[(3,13),(3,14),(3,15),(4,16)]
    # A compact witness set found by slope branching and exact separation.
    # Spell out the histories so that changes in cut ordering cannot matter.
    z0="0"*17+"+"*93+"-"*20
    small=[z0]+["0"*44+"+"*13+"-"*4+"+-"*i+"+"+"+-"*(15-i)+"+"*38 for i in (11,10)]
    large=[z0]+[s[:-1]+"-" for s in small[1:]]
    pivot=2*F(values(z0)[cols[0]][1],DEN)-G
    def system(hist,t):
        return [[1]*len(cols)]+[[component(z,k,t) for k in cols] for z in hist]
    def primal(hist,t):
        return dict(zip(cols,linear(system(hist,t),[1,0,0,0])))
    def excess(t):
        # The basis uses two histories ending in a gain. Locate the crossing
        # with their terminal-harm counterparts. Bisection is only a search
        # device. Neither monotonicity nor convergence is needed by the proof.
        w=primal(small,t)
        return max(sum(w[k]*component(z,k,t) for k in cols) for z in large[1:])
    lo,hi=pivot,pivot+F(1,10**10)
    assert excess(lo)<0<excess(hi)
    for _ in range(56):
        mid=(lo+hi)/2
        if excess(mid)>0:
            hi=mid
        else:
            lo=mid
    w=primal(small,lo)
    assert min(w.values())>0 and sum(w.values())==1 and net(w,r)>=H
    assert support(w,lo)==H*(G-lo)
    sides=[]
    for hist,a,b in ((small,-G,lo),(large,lo,G)):
        price=linear(list(zip(*system(hist,lo))),[v[k] for k in cols])
        assert min(price[1:])>=0
        mu=dict(zip(hist,price[1:]))
        def bound(t):
            return max(v[k]-sum(m*component(z,k,t) for z,m in mu.items()) for k in v)
        ub=max(bound(a),bound(b))
        print('interval',float(a),float(b),'mu',[float(x) for x in price[1:]],
              'ub',float(ub),'endpoint gaps',float(bound(a)-net(w,v)),float(bound(b)-net(w,v)))
        assert ub==price[0]
        sides.append(dict(lo=str(a),hi=str(b),dual={z:str(x) for z,x in mu.items()},upper=str(ub)))
    lower=net(w,v)
    upper=max(F(row["upper"]) for row in sides)
    prev=F(read("joint50.json")["train_mean_frac"])
    mix=[dict(L=k[0],u=k[1],weight=str(x),probability=float(x)) for k,x in w.items()]
    print('slope',float(lo),'weights',[(k,float(x)) for k,x in w.items()])
    print('net',float(lower),'release',float(net(w,r)),'remaining',float(upper-lower),
          'original gap',float(upper-prev))
    return dict(rho=str(H),gamma=str(G),slope=str(lo),slope_float=float(lo),
                eligible=len(grid),mix=mix,train_mean=float(lower),train_mean_frac=str(lower),
                train_release=float(net(w,r)),train_release_frac=str(net(w,r)),
                support=str(H*(G-lo)),support_limit=str(H*(G-lo)),worst_history=z0,
                upper=str(upper),upper_float=float(upper),gap=str(upper-lower),
                gap_float=float(upper-lower),original=str(prev),original_gap=str(upper-prev),
                original_gap_float=float(upper-prev),intervals=sides)

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ans=build()
    (ROOT/"envelope.json").write_text(json.dumps(ans,indent=1)+"\n",encoding="utf8",newline="\n")
