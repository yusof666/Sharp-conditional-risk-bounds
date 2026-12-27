"""Post-review diagnostics. Run in the research data folder, Python 3.10+.
Uses only the standard library. No dependency on either original scoring routine.
"""
import csv, json, math
from pathlib import Path
from fractions import Fraction as F
from math import comb as C
from functools import lru_cache

HERE=Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("Run with assertions enabled.")
tables=HERE/'tables'
bundle=HERE/'study2'/'ijar02'
N0,A=130,53
D=C(N0,A)

def read_table(name):
    with (tables/name).open(encoding='utf-8') as h:return list(csv.DictReader(h))

def load(path):
    return json.loads((bundle/(path+'.json')).read_bytes())

def policy(doc):
    return {(x['L'],x['u']):F(x['weight']) for x in doc['mix']}

gates={'scalar':{(3,16):F(1)},'random':policy(load('baseline/scalar')['1/2/randomized']),
       'same':policy(load('baseline/same50')),'exact':{(3,14):F(1)},
       'joint':policy(load('baseline/joint50')),'resize':{(4,16):F(1)}}

@lru_cache(None)
def fill(ties,tail,left,cap):
    # reviewed ties in prefix plus arbitrary reviewed suffix positions
    if left<0 or cap<0:return 0
    return sum(C(ties,b)*C(tail,left-b) for b in range(max(0,left-tail),min(cap,left,ties)+1))

def score(z,L,u):
    # Partition masks by their final accepted prefix and its reviewed counts.
    assert len(z)==N0
    r=e=v=0
    for j in range(20+u,N0+1):
        terminal=j==N0
        if not terminal and z[j]!='-':continue
        p=z.count('+',0,j)
        b=z.count('-',0,j)
        c=j-p-b
        for h in (range(min(b,L)+1) if terminal else [L]):
            if h>b:continue
            for g in range(u,min(p,A-h,j-20-h)+1):
                num=fill(c,0 if terminal else N0-j-1,A-h-g-int(not terminal),j-20-h-g)
                n=num*C(p,g)*C(b,h)
                diff=(p-g)-(b-h)
                r+=n
                e+=n*int(diff<=0 or b-h>15)
                v+=n*diff
    assert 0<=e<=r<=D
    return r,e,v

def integrate(vec,k,s,den):
    """Propagate a weight and three additive target totals over partial splits.
    A pilot adds a success/failure bit, whereas a target adds its mean outcome.
    The common denominator at pilot degree k is den**k (one extra den for totals).
    """
    n=len(vec)
    states={(0,0):[1,0,0,0]}
    for j,(r,e,v) in enumerate(vec):
        new={}
        for (used,i),(p,a,b,c) in states.items():
            if j-used<n-k:
                # Put this batch in the target collection.
                row=new.setdefault((used,i),[0]*4)
                row[0]+=p;row[1]+=a+p*r;row[2]+=b+p*e;row[3]+=c+p*v
            if used<k:
                for bit,weight in [(0,den-r),(1,r)]:
                    row=new.setdefault((used+1,i+bit),[0]*4)
                    row[0]+=p*weight;row[1]+=a*weight;row[2]+=b*weight;row[3]+=c*weight
        states=new
    base=C(n,k)*den**k
    assert sum(row[0] for row in states.values())==base
    for a in range(3):
        assert sum(v[a+1] for v in states.values())*n==base*(n-k)*sum(t[a] for t in vec)
    p,r,e,v=[sum(row[a] for (_,i),row in states.items() if i>=s) for a in range(4)]
    return F(p,base),F(r,base*den*(n-k)),F(e,base*den*(n-k)),F(v,base*den*n)

def compute():
    saved=read_table('value.csv')
    out=[]
    for stage,N,k,s,source in [('retrieval',60,30,23,'retrieval'),('temporal',40,20,16,'holdout/results')]:
        histories=load(source+'/histories')['lists']
        points=[{g:score(z['z'],*g) for g in set().union(*gates.values())} for z in histories]
        assert len(points)==N
        for arm,w in gates.items():
            assert sum(w.values())==1
            scale=math.lcm(*(x.denominator for x in w.values()))
            vec=[tuple(sum(int(scale*a)*p[g][i] for g,a in w.items()) for i in range(3)) for p in points]
            P,Dstar,Jstar,U=integrate(vec,k,s,D*scale)
            raw=F(sum(t[2] for t in vec),D*scale*N)
            expected=next(a for a in saved if a['stage']==stage and a['policy']==arm and int(a['s'])==s)
            for key,x in zip(['pass_probability','net_per_input','pooled_conditional','net_without_screen'],[P,U,Jstar/Dstar,raw]):
                assert math.isclose(float(x),float(expected[key]),rel_tol=1.e-13,abs_tol=1.e-14)
            out.append(dict(stage=stage,arm=arm,k=k,s=s,pass_rate=float(P),decision_release=float(Dstar),
                decision_unsafe=float(Jstar),risk=float(Jstar/Dstar),gain=float(U),raw=float(raw),
                reviews=float(A*(k+P*(N-k)))))
    return out

def main():
    out=compute()
    z='+'*14+'0'*44+'-'*4+'+-'*15+'+'*38
    r,e,_=score(z,3,14)
    assert r==e>0
    p=F(r,D)
    # Every release is unsafe, and a pilot can pass with strictly positive probability.
    rare=sum(C(20,i)*p**i*(1-p)**(20-i) for i in range(16,21))
    assert 0<rare<F(1,20)
    # A supporting upper bound follows from the exact hull. Direct gives a
    # second, slightly looser, independent upper bound on the excess probability.
    direct=1-F(sum(C(x+3,3)*C(x+y,y)*C(130-5-2*x-y,53-4-y) for x in range(16) for y in range(14)),D)
    assert p<=direct and F(19,400)*direct<F(1703,10**6)
    diagnostics=dict(rows=out,rare_pass=float(rare),additive_bound=float(direct*F(19,400)))
    print('Rows verified:',len(out),'rare_pass',float(rare),'additive_bound',diagnostics['additive_bound'])
    for x in out:
        print(x['stage'],x['arm'],*[round(x[k],6) for k in ['pass_rate','decision_release','risk','gain','reviews']])
    encoded=json.dumps(diagnostics,indent=2)+'\n'
    assert json.loads((HERE/'policy_replay.json').read_bytes())==diagnostics
if __name__=='__main__':main()
