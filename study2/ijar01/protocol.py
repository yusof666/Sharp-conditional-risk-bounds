"""Inputs, support hulls, and exact comparison against the constant-gate Direct formula."""
from extreme import *
import csv,json,hashlib
from pathlib import Path

def load(p):return json.loads(Path(p).read_bytes())
def dump(p,obj):
    s=json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False)+'\n'
    Path(p).write_text(s,encoding='utf8',newline='\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def table(p,rows):
    with open(p,'w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def spec(row):
    return Design(*(int(row[k]) for k in ('A','a','L','u','q','m')))
def encode(row):
    return ''.join('0+-'[x] for x in row['marks'])
def stable():
    return [r for r in load('inputs/lists.json') if r['group']=='stable']
def mainrows():
    return [r for r in stable() if r['policy'] in ['previous','resize','joint','tail']]
def cases():
    return {row['policy']:spec(row) for row in mainrows()}
def direct(d):
    # Left gaps of omissions before audit L+1. Only x<=Q can be safe.
    A,a,L,u,q=d.A,d.a,d.L,d.u,min(d.q,(d.n-1)//2)
    safe=0
    for x in range(q+1):
        for z in range(min(u,a-L)):
            safe+=comb(x+L,L)*comb(x+z,z)*comb(A-L-2-2*x-z,a-L-1-z)
    return d.den-safe

def hull(oracle):
    """Upper concave hull as extreme vertices and witnesses."""
    D=oracle.d.den
    def rec(l,h):
        s=Fraction(h.e-l.e,h.r-l.r)
        v=oracle.support(s)
        gap=v.e-l.e-s*(v.r-l.r)
        assert gap>=0
        if gap==0:return [l]
        assert l.r<v.r<h.r
        return rec(l,v)+rec(v,h)
    stop=oracle.support(-D-1)
    assert stop.r==D
    z=rec(oracle.support(2),stop)+[stop]
    assert all((y.e-x.e)*(w.r-y.r)>(w.e-y.e)*(y.r-x.r) for x,y,w in zip(z,z[1:],z[2:]))
    return z
def at(z,x):
    for l,h in zip(z,z[1:]):
        if l.r<=x<=h.r:
            s=Fraction(h.e-l.e,h.r-l.r)
            return (l.e+s*(x-l.r))/x,s,l,h
    raise ValueError(x)
def need(z,target=Fraction(1,20)):
    D=z[-1].r
    if z[1].e<=target*z[1].r:return Fraction(0)
    for l,h in zip(z,z[1:]):
        if l.e>target*l.r and h.e<=target*h.r:
            s=Fraction(h.e-l.e,h.r-l.r)
            return (l.e-s*l.r)/((target-s)*D)
    return None
def getverts(z):
    return [dict(R=v.r,E=v.e,history=v.z) for v in z]
def audit_vertices(d,z):
    for v in z:
        x=history_score(d,v.z)
        assert (x['r'],x['e'])==v.point()
    assert max(v.e for v in z)<=direct(d)

if __name__=='__main__':
    from collections import Counter
    tiny=load('check/brute.json');ref=load('check/upper.json')
    assert len(tiny)==len(ref)==2520
    dist=Counter();bb=0;fixed=0
    for a,b in zip(tiny,ref,strict=True):
        d=spec(a);o=Oracle(d);z=hull(o);audit_vertices(d,z)
        assert [list(v.point()) for v in z]==b['upper']
        assert max(v.e for v in z)==max(i[1] for i in a['points'])
        for x,y,t in b['support']:
            v=o.support(Fraction(x,y))
            assert y*v.e-x*v.r==t
        if d.m==0:assert max(v.e for v in z)==direct(d)
        dist[len(z)]+=1
        bb+=len(a['points']);fixed+=sum(1 for _ in b['support'])
    out=dict(designs=len(tiny),same_release_maxima=bb,extra_directions=fixed,hull_sizes=dict(dist))
    dump('results/brute_match.json',out);print(out)
