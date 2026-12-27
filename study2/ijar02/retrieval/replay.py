"""Run from ijar02. Exact probabilities over the split AND pilot outcomes.
Paired simulations share the permutation and each actual without-replacement mask."""
import sys, csv, json, hashlib
from pathlib import Path
from math import comb
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'ijar01'))
from protocol import *
N,A,a=60,130,53;D=comb(A,a);B=20000
rules={'exact':(3,14),'scalar':(3,16),'resize':(4,16)}
R=Path('retrieval');O=Path('results')

def pilot_dp(c):
    # j = number assigned to pilot, s = releases there.
    # (weight, expected unnormalized net of the complement, likewise R,E)
    states={(0,0):[1,0,0,0]}
    for v in c:
        nxt={}
        for (j,s),vals in states.items():
            for J,S,mass in [(j,s,1),(j+1,s,D-v['r']),(j+1,s+1,v['r'])]:
                out=nxt.setdefault((J,S),[0]*4)
                out[0]+=vals[0]*mass
                for b,k in enumerate(('net','r','e'),1):
                    out[b]+=vals[b]*mass+(vals[0]*v[k] if j==J else 0)
        states=nxt
    for j in (10,20,30,40,50):
        assert sum(states[j,s][0] for s in range(j+1))==comb(N,j)*D**j
        for b,k in enumerate(('net','r','e'),1):
            assert sum(states[j,s][b] for s in range(j+1))==comb(N-1,j)*D**j*sum(v[k] for v in c)
    return states

def exact_log(states,k,s):
    denom=comb(N,k)*D**k
    mass,g,r,e=(sum(states[k,i][j] for i in range(s,k+1)) for j in range(4))
    return dict(prob_pass=mass/denom,expected_net_per_source=g/(denom*N*D),net_per_target=g/(denom*(N-k)*D),
                pooled_conditional=e/r if r else None,expected_target_R_if_pass=r/(mass*D*(N-k)) if mass else None)

def first(z,aud,L,u):
    g=h=t=G=H=0
    x=(0,0,0,0)
    for i,v in enumerate(z):
        if i in aud:g+=v=='+';h+=v=='-'
        else:G+=v=='+';H+=v=='-';t+=1
        if h<=L and g>=u and t>=20:x=(i+1,G-H,H,int(G<=H or H>15))
    return x
def simulate(h):
    rng=np.random.default_rng(1729022)
    permutations=np.argsort(rng.random((B,N)),axis=1)
    out={name:np.empty((B,N),np.int8) for name in rules}
    masks=np.array([[1 if v=='+' else -1 if v=='-' else 0 for v in row['z']] for row in h],np.int8)
    for start in range(0,B,100):
        shape=(100,N,A);z=slice(start,start+100)
        # Clipped random ranks. Exactly 53 distinct audited positions per list.
        indices=np.argpartition(rng.random(shape),a-1,axis=2)[:,:,:a]
        audited=np.zeros(shape,bool)
        np.put_along_axis(audited,indices,True,axis=2)
        g=np.cumsum(audited&(masks==1),axis=2,dtype=np.uint8)
        bad=np.cumsum(audited&(masks==-1),axis=2,dtype=np.uint8)
        cov=np.cumsum(~audited,axis=2,dtype=np.uint8)>=20
        for name,(L,u) in rules.items():
            ok=np.any((g>=u)&(bad<=L)&cov,axis=2)
            out[name][z]=np.take_along_axis(ok,permutations[z],1)
    return permutations,out

def run():
    h=load(R/'histories.json')
    assert sha(R/'actions.json')==h['actions']
    act=load(R/'actions.json');dec=load(R/'decision.json')
    assert sha(R/'decision.json')==act['decision'] and sha(R/'lock.json')==dec['lock']
    pilot=h['pilot'];target=sorted(set(range(N))-set(pilot))
    assert len(set(target))==len(set(pilot))==30 and len(h['lists'])==60
    with open(O/'critical.csv',encoding='utf8') as f:grid=[v for v in csv.DictReader(f) if v['N']=='60']
    summary=[];allc={};each=[]
    for name,(L,u) in rules.items():
        c=[];d=Design(A,a,L,u,15,20);firsts=[]
        for i,t in enumerate(h['lists']):
            s=history_score(d,t['z']);c.append(s)
            w,g,H,b=first(t['z'],set(t['positions']),L,u)
            assert w==act['widths'][str((L,u))][i]
            firsts.append(dict(yes=int(w>0),net=g,bad=b))
            each.append(dict(i=i,source=t['source'],pilot=int(i in pilot),policy=name,threads=t['threads'],
                    available=t['candidates'],r=s['r']/D,e=s['e']/D,net=s['net']/D,
                    conditional=s['e']/s['r'] if s['r'] else None,width=w,first_net=g,first_error=b))
        if name=='exact':assert [firsts[j]['yes'] for j in pilot]==dec['bits']
        allc[name]=c
        for group,indices in [('pilot',pilot),('target',target),('all',range(N)),('HN',range(38)),('Reddit',range(38,N))]:
            f={k:sum(c[i][k] for i in indices) for k in c[0]}
            summary.append(dict(policy=name,block=group,n=len(indices),**{k:f[k]/(len(indices)*D) for k in ('net','r','e','gain','harm')},
                 conditional=f['e']/f['r'] if f['r'] else None,premise=int(f['r']*2>=len(indices)*D),
                 **{'first_'+k:sum(firsts[i][k] for i in indices) for k in ('yes','net','bad')}))
    dump(O/'exact.json',allc);table(O/'batches.csv',each);table(O/'heldout.csv',summary)
    print(summary[:2],flush=True)
    idx,mask=simulate(h['lists'])
    rows=[]
    for name,c in allc.items():
        states=pilot_dp(c)
        n=np.array([x['net']/D for x in c]);r=np.array([x['r']/D for x in c]);e=np.array([x['e']/D for x in c])
        for settings in grid:
            k=int(settings['k']);t=N-k
            pilot_yes=mask[name][:,:k].sum(1)
            ri=r[idx[:,k:]].mean(1);ni=n[idx[:,k:]].mean(1);ei=e[idx[:,k:]].mean(1)
            assert np.min(abs(ri-.50))>1.e-11
            for setting in ('iid','moment','pb'):
                s=int(settings[setting]);clear=pilot_yes>=s
                v=exact_log(states,k,s)
                assert abs(clear.mean()-v['prob_pass'])<.02
                rows.append(dict(policy=name,k=k,method=setting,critical=s,**v,
                     pilot_cost=k*a,net_all_no_screen=n.mean(),lowest_R=np.sort(r)[:t].mean(),
                     simulated=B,pass_count=int(clear.sum()),false_certs=int((clear&(ri<=.50)).sum()),
                     false_risk_count=int((clear&(ei>.05*ri)).sum()),
                     avg_target_net=(ni*clear).mean(),skipped_if_reject=(ni*(~clear)).mean()))
    table(O/'pilot_sweep.csv',rows)
if __name__=='__main__':
    assert __debug__
    run()
