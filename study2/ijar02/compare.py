"""Run from ijar02. Equal list weighting. Exact finite review and gate randomization averages."""
from pathlib import Path
from fractions import Fraction as F
import sys, json
from math import comb
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ijar01'))
from protocol import load,sha,table,dump,Design,history_score
from check.verify_vertices import score
A,a,q,m=130,53,15,20
D=comb(A,a)
H=Path('holdout/results')
R=Path('results')
def weights():
    w=lambda v:{(i['L'],i['u']):F(i['weight']) for i in v}
    p=dict(scalar={(3,16):F(1)},random=w(load('baseline/scalar.json')['1/2/randomized']['mix']),
          same=w(load('baseline/same50.json')['mix']),exact={(3,14):F(1)},
          joint=w(load('baseline/joint50.json')['mix']),resize={(4,16):F(1)})
    assert all(sum(g.values())==1 and all(x>=0 for x in g.values()) for g in p.values())
    return p
def initial(z,pos):
    if len(z)<130:return [0]*4
    for j in range(130,0,-1):
        s=[z[i] for i in pos if i<j]
        if j-len(s)>=20 and s.count('+')>=14 and s.count('-')<=3:
            t=[z[i] for i in range(j) if i not in pos]
            g=t.count('+')-t.count('-')
            return [j,g,t.count('-'),int(g<=0 or t.count('-')>15)]
    return [0]*4

def negative(z,L,u):
    """Extra diagnostic: strictly negative net, distinct from zero or cap exceedance."""
    p=b=t=y=0
    for j,v in enumerate(z+'!'):
        if v in '-!' and p>=u:
            last=v=='!'
            left=0 if last else A-j-1
            for h in range(0 if last else L,min(b,L)+1):
                rem=a-h-int(not last)
                for g in range(max(u,p-b+h+1,rem-t-left),min(rem,p,j-m-h)+1):
                    ways=sum(comb(t,i)*comb(left,rem-g-i) for i in range(max(0,rem-g-left),min(t,j-m-h-g,rem-g)+1))
                    y+=comb(p,g)*comb(b,h)*ways
        p+=v=='+';b+=v=='-';t+=v=='0'
    return y

def evaluate(z):
    p=weights();out={};kinds=['net','gain','harm','changed','r','e','over','nonpos','both','negative']
    if len(z)<130:return {k:dict.fromkeys(kinds,F()) for k in p}
    for L,u in sorted({v for arm in p.values() for v in arm}):
        d=Design(A,a,L,u,q,m);c=history_score(d,z)
        assert (c['r'],c['e'],c['net'])==score(z,A,a,L,u,q,m)
        c['negative']=negative(z,L,u)
        assert c['negative']<=c['nonpos']
        out[L,u]=c
    return {k:{h:sum(v*out[pair][h] for pair,v in w.items())/D for h in kinds} for k,w in p.items()}

def ij01():
    src=Path('../ijar01/fresh/results')
    f=load(src/'lock.json');g=load(src/'scored.json')
    rows=[]
    for k,h in f['scores'].items():
        path=src/('marks_'+k+'.npz');assert g['marks'][k]==sha(path)
        with np.load(path) as file:z=''.join('0+-'[v] for v in file['sign'][h['order'][:A]])
        rows.append(dict(profile=k,z=z))
    dump(R/'known.json',rows)

def ij02():
    base=Path('fresh/results')
    f=load(base/'lock.json');g=load(base/'scored.json')
    out=[]
    for k,h in f['scores'].items():
        path=base/('marks_'+k+'.npz');assert g['marks'][k]==sha(path)
        with np.load(path) as file:z=''.join('0+-'[v] for v in file['sign'][h['order'][:A]])
        out.append(dict(profile=k,z=z))
    return out
def summarize(group,points):
    n=len(points);avg={};summary=[]
    for arm in weights():
        a={k:sum(v[arm][k] for v in points)/n for k in points[0][arm]}
        avg[arm]=a
        summary.append(dict(group=group,arm=arm,n=n,**{k:float(v) for k,v in a.items()},
          conditional=float(a['e']/a['r']) if a['r'] else None,premise=int(2*a['r']>=1),
          individual_meet=sum(2*v[arm]['r']>=1 for v in points),individual_exceed=sum(20*v[arm]['e']>v[arm]['r'] for v in points)))
    diffs=[]
    for arm,ref in [('exact','scalar'),('exact','random'),('exact','same'),('joint','same'),('joint','exact'),('resize','exact')]:
        x=[v[arm]['net']-v[ref]['net'] for v in points]
        u=sum(x)/n;leave=[(sum(x)-v)/(n-1) for v in x]
        assert u==avg[arm]['net']-avg[ref]['net']
        diffs.append(dict(group=group,pair=arm+'-'+ref,n=n,mean=float(u),min=float(min(x)),max=float(max(x)),
                wins=sum(v>0 for v in x),ties=sum(v==0 for v in x),loo_low=float(min(leave)),loo_high=float(max(leave))))
    return summary,diffs

def temporal(y,pts):
    assert sha(H/'actions.json')==y['actions']
    act=load(H/'actions.json');dec=load(H/'decision.json')
    assert sha(H/'decision.json')==act['decision']
    idx=sorted(set(range(40))-set(y['pilot']));assert act['target']==idx
    outcomes=[initial(x['z'],x['positions']) for x in y['lists']]
    assert dec['bits']==[int(outcomes[j][0]>0) for j in y['pilot']]
    assert act['potential']==[outcomes[i][0] for i in idx]
    assert sum(dec['bits'])==dec['count'] and dec['threshold']==16
    assert dec['clear']==(dec['count']>=16)
    sums={k:sum(pts[i]['exact'][k] for i in idx) for k in ('r','e','net')}
    valid=bool(sums['r']>10 and 20*sums['e']<=sums['r'])
    data=dict(pilot=dec['count'],certified=dec['clear'],true_target=valid,passed=valid and dec['clear'],
            first_releases=sum(outcomes[i][0]>0 for i in idx),first_errors=sum(outcomes[i][-1] for i in idx),
            first_net=sum(outcomes[i][1] for i in idx),deployment_net=sum(outcomes[i][1] for i in idx) if dec['clear'] else 0,
            skipped_pilot_net=sum(outcomes[i][1] for i in y['pilot']),expected_pilot_net=float(sum(pts[i]['exact']['net'] for i in y['pilot'])),
            expected_target_total=float(sums['net']),expected_net_per_incoming=float(sums['net']/40) if dec['clear'] else 0,
            target_R=float(sums['r']/20),target_E=float(sums['e']/20),conditional=float(sums['e']/sums['r']) if sums['r'] else None)
    print(data);dump(R/'temporal.json',data)

def main():
    if '--prepare' in sys.argv:ij01()
    rows=[];diffs=[];detail=[]
    for name in ['ij01','ij02','retrieval','temporal']:
        if name=='temporal' and '--early' in sys.argv:continue
        if name in ('ij01','ij02'):
            data=load(R/'known.json') if name=='ij01' else ij02()
            groups={'all':list(range(len(data)))}
        else:
            y=load((H if name=='temporal' else Path('retrieval'))/'histories.json')
            data=y['lists'];groups=dict(all=list(range(len(data))),pilot=y['pilot'],target=sorted(set(range(len(data)))-set(y['pilot'])))
        pts=[]
        for j,x in enumerate(data):
            v=evaluate(x['z']);pts.append(v)
            for arm,c in v.items():
                detail.append(dict(stage=name,index=j,profile=x.get('profile',x.get('source',name)),arm=arm,
                    **{k:float(b) for k,b in c.items()},conditional=float(c['e']/c['r']) if c['r'] else None))
        for subset,idx in groups.items():
            r,d=summarize(name+'_'+subset,[pts[i] for i in idx])
            rows.extend(r);diffs.extend(d)
        if name=='temporal':temporal(y,pts)
        print('checked',name,len(pts),flush=True)
    suffix='_pre' if '--early' in sys.argv else ''
    for filename,data in [('arms',rows),('pairs',diffs),('details',detail)]:table(R/(filename+suffix+'.csv'),data)
if __name__=='__main__':
    assert __debug__
    main()
