"""Ordinal-only matched transfer. Invoke from fresh/. Gate weights are frozen separately."""
from pathlib import Path
import sys,math,random,json,csv
import numpy as np
from fractions import Fraction as Q
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'ijar01'))
from protocol import load,dump,table,sha,Design,history_score,direct,comb
from check.verify_vertices import score as forward
R=Path('results');B=Path('../baseline')
A,a,q,m=130,53,15,20
D=comb(A,a)
rules={'loose':(3,13),'exact':(3,14),'mid':(3,15),'scalar':(3,16),'resize':(4,16)}
keys=list(rules)
def policies():
    def law(rows):
        names={pair:key for key,pair in rules.items()}
        w={names[(r['L'],r['u'])]:Q(r['weight']) for r in rows}
        assert sum(w.values())==1 and min(w.values())>=0
        return w
    return {**{k:{k:Q(1)} for k in keys},
          'random':law(load(B/'scalar.json')['1/2/randomized']['mix']),
          'same':law(load(B/'same50.json')['mix']),'joint':law(load(B/'joint50.json')['mix'])}
def mix(x,w):return sum(x[k]*p for k,p in w.items())
def sample(w,i):
    den=math.lcm(*(x.denominator for x in w.values()))
    r=random.Random(180503+i).randrange(den)
    for k,v in w.items():
        r-=int(v*den)
        if r<0:return k
    raise AssertionError()
def ranking(r,idx):
    ids=idx[np.argsort(-r['W'][idx],kind='stable')[:2000]]
    c=np.sort(ids[r['changed'][ids]])
    w=np.zeros(len(c),dtype='int64')
    for scale,col in zip((1,3),r['U'][c].T,strict=True):
        cnt=np.bincount(col)
        w+=scale*(2*cnt.cumsum()-cnt)[col]
    return ids,c[np.argsort(-w,kind='stable')]
def first(z,pos,L,u):
    if len(z)<A:return (0,0,0,0)
    audited=set(pos)
    for j in range(A,0,-1):
        v=[z[k] for k in pos if k<j]
        if j-len(v)>=m and v.count(1)>=u and v.count(-1)<=L:
            out=[x for k,x in enumerate(z[:j]) if k not in audited]
            return j,sum(out),out.count(-1),int(sum(out)<=0 or out.count(-1)>q)
    return (0,0,0,0)

@lru_cache(None)
def part(t,s,k,h):
    if h<0 or k<0 or k>t+s:return 0
    if h>=min(k,t):return comb(t+s,k)
    return sum(comb(t,i)*comb(s,k-i) for i in range(max(0,k-s),h+1))
@lru_cache(None)
def net_edge(j,p,b):
    # All common stopping events grouped by the number of reviewed gains.
    t=j-p-b;end=j==A;s=0 if end else A-j-1
    ret=[]
    for L in (3,4):
        u=13 if L==3 else 16
        acc=[0]*(17-u)
        for h in range(0 if end else L,min(L,b)+1):
            C=comb(b,h)
            for g in range(u,min(p,a-h-int(not end),j-m-h)+1):
                count=C*comb(p,g)*part(t,s,a-h-int(not end)-g,j-m-h-g)
                acc[min(g,16)-u]+=count*(p-g-b+h)
        for i in range(len(acc)-2,-1,-1):acc[i]+=acc[i+1]
        ret.extend(acc)
    return ret
def fast(z):
    if len(z)<A:return [0]*5
    p=b=0;total=[0]*5
    for j,t in enumerate(z[:A]+[None]):
        if (t is None or t<0) and p>=13:
            vv=net_edge(j,p,b)
            for r,v in enumerate(vv):total[r]+=v
        if t==1:p+=1
        if t==-1:b+=1
    return total
def test():
    rng=np.random.default_rng(32)
    for i in range(85):
        z=rng.choice([1,-1,0],A,p=[.51,.14,.35]).tolist()
        z[:i]=[1]*i
        s=''.join('0+-'[k] for k in z)
        assert [history_score(Design(A,a,L,u,q,m),s)['net'] for L,u in rules.values()]==fast(z)
    assert fast([1]*129)==[0]*5
    print('85 five-way count tests passed',flush=True)
def profile(f,sc,widths,name,i):
    file=R/(name+'.npz');marks=R/('marks_'+name+'.npz')
    assert sha(file)==f['ordinal'][name] and sha(marks)==sc['marks'][name]
    with np.load(file) as h:r=dict(h)
    with np.load(marks) as h:r['sign']=h['sign']
    n=len(r['W']);group=r['group'];G=int(group.max())+1;idx=np.arange(n)
    req,v=ranking(r,idx)
    assert req.tolist()==f['scores'][name]['request'] and v[:A].tolist()==f['scores'][name]['order']
    z=r['sign'][v[:A]].tolist();text=''.join('0+-'[k] for k in z)
    pos=f['pos'][name.split('_')[0]]
    counts={};initial={}
    for k,(L,u) in rules.items():
        d=Design(A,a,L,u,q,m)
        assert 20*direct(d)<=D
        if len(z)>=A:
            c=history_score(d,text)
            assert (c['r'],c['e'],c['net'])==forward(text,A,a,L,u,q,m)
        else:c=dict(r=0,e=0,net=0,changed=0,over=0,nonpos=0,both=0,gain=0,harm=0)
        counts[k]=c
        initial[k]=first(z,pos,L,u)
        assert initial[k][0]==widths[name][k]
    assert [counts[k]['net'] for k in keys]==fast(z)
    results=[]
    for arm,w in policies().items():
        chosen=sample(w,i)
        c={k:mix({j:y[k] for j,y in counts.items()},w) for k in counts['exact']}
        width,net,loss,bad=initial[chosen]
        results.append(dict(profile=name,arm=arm,**{k:float(x/D) for k,x in c.items()},
          conditional=float(c['e']/c['r']) if c['r'] else None,cert_premise=bool(c['r']*2>=D),
          realized_safe=bool(c['r']>0 and c['e']*20<=c['r']),first=chosen,width=width,first_net=net,first_harm=loss,first_bad=bad))
    rng=np.random.default_rng(2604171+i//2)
    draws={k:[] for k in keys};short=0
    for _ in range(2000):
        counts_per_group=np.bincount(rng.integers(G,size=G),minlength=G)
        _,c=ranking(r,np.repeat(idx,counts_per_group[group]))
        short+=int(len(c)<A)
        for k,x in zip(keys,fast(r['sign'][c[:A]].tolist()),strict=True):draws[k].append(x/D)
    print(name,len(z),'short',short,net_edge.cache_info(),flush=True)
    return results,counts,draws,short
def run():
    f=load(R/'lock.json');sc=load(R/'scored.json');dec=load(R/'decisions.json')
    if 'protocol' in f:
        assert sha(R/'decisions.json')==sc['decisions'] and dec['partial']==sha(R/'partial.json')
        assert load(R/'partial.json')['lock']==sha(R/'lock.json') and f['protocol']==sha(R/'protocol.json')
        for k,v in load(R/'protocol.json')['hashes'].items():assert sha(k)==v
    records=[];c={};draws={};short={}
    names=[g+'_'+t for g in ('sciq','logiqa') for t in ('q17','phi')]
    for i,k in enumerate(names):
        x,c[k],draws[k],short[k]=profile(f,sc,dec['widths'],k,i);records+=x
    arms={};diffs={};fits={}
    for a,w in policies().items():
        subset=[x for x in records if x['arm']==a]
        y={k:sum(row[k] for row in subset)/4 for k in ['r','e','net','changed','gain','harm','first_net','first_bad']}
        y['conditional']=y['e']/y['r'] if y['r'] else None
        y['all']=all(x['cert_premise'] and x['realized_safe'] for x in subset)
        arms[a]=y
        fits[a]=np.array([sum(float(p)*np.asarray(draws[k][h]) for h,p in w.items()) for k in names])
    for x,y in [('exact','random'),('exact','scalar'),('exact','same'),('joint','same'),('joint','exact'),('resize','exact')]:
        delta=fits[x]-fits[y];m=delta.mean(0)
        qs=lambda v:np.quantile(v,[.025,.5,.975]).tolist()
        diffs[x+'-'+y]=dict(difference=arms[x]['net']-arms[y]['net'],quantiles=qs(m),
              positive=int((m>0).sum()),by={k:qs(v) for k,v in zip(names,delta)},
              passes=bool(arms[x]['all'] and arms[y]['all'] and qs(m)[0]>0))
    table(R/'profiles.csv',records)
    dump(R/'counts.json',c);dump(R/'draws.json',draws)
    dump(R/'summary.json',dict(arms=arms,differences=diffs,short=short))
    print(diffs['exact-random'])
if __name__=='__main__':
    assert __debug__
    test()
    if '--self' not in sys.argv:run()
