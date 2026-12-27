"""All-split operational utility. Full joint law of k-pilot successes and one target.
The target's gate coin and audit are fresh. No search across pilot outcomes."""
from compare import *
from math import lcm
import csv

def products(points,k):
    # Coefficients of product_i [1+y(1-r_i+r_i x)].
    # Integrate over pilots, not histories. Common integer denominator C.
    N=len(points)
    C=lcm(*(v['r'].denominator for v in points))
    p=[int(v['r']*C) for v in points]
    f=[[0]*(k+1) for _ in range(k+1)]
    f[0][0]=1
    for n,u in enumerate(p,1):
        for j in range(min(n,k),0,-1):
            for s in range(j+1):
                f[j][s]+=(C-u)*f[j-1][s]+(u*f[j-1][s-1] if s else 0)
    den=C**k*comb(N,k)
    assert sum(f[k])==den
    # Divide successively by the contribution of one target. Its net
    # expectation may then be used without conditioning on the same audit.
    single=[]
    for u in p:
        prev=[1]
        for j in range(1,k+1):
            prev=[f[j][s]-((C-u)*prev[s] if s<j else 0)-(u*prev[s-1] if s else 0) for s in range(j+1)]
        assert min(prev)>=0 and sum(prev)==C**k*comb(N-1,k)
        single.append(prev)
    assert all(sum(y[s] for y in single)==(N-k)*f[k][s] for s in range(k+1))
    return den,f[k],single

def calc(rows,N,k,name,policy,thresholds):
    assert len(rows)==N
    den,f,p=products(rows,k);out=[]
    t=N-k
    least=sum(sorted(x['r'] for x in rows)[:t])/t
    weakest=sum(sorted((v['r']/20-v['e'] for v in rows))[:t])/t
    avg=sum(v['net'] for v in rows)/N
    for s in thresholds:
        cnt=sum(f[s:]);passed=F(cnt,den)
        weight=[F(sum(y[s:]),den) for y in p]
        assert sum(weight)==passed*t
        total={k:sum(w*v[k] for w,v in zip(weight,rows)) for k in ('r','e','net')}
        net=total['net']/N;miss=avg*t/N-net;cond=total['e']/total['r'] if total['r'] else None
        assert net+miss+avg*k/N==avg
        out.append(dict(stage=name,policy=policy,N=N,k=k,s=s,pass_probability=float(passed),
           reject=float(1-passed),min_remaining_R=float(least),min_slack=float(weakest),net_without_screen=float(avg),
           pilot_loss=float(avg*k/N),rejection_loss=float(miss),net_per_input=float(net),net_per_target=float(net*N/t),
           net_per_target_if_pass=float(net*N/t/passed) if passed else None,pooled_conditional=float(cond) if cond!=None else None))
    return out
def run():
    out=[];mass=[]
    for name,n,k,ss in [('temporal',40,20,[15,16,17]),('retrieval',60,30,[20,23])]:
        f=load((H if n==40 else Path('retrieval'))/'histories.json')
        vec=[]
        for b in f['lists']:
            z=b['z']
            assert len(z)==A
            base={key:history_score(Design(A,a,*key,q,m),z) for key in {(L,u) for w in weights().values() for L,u in w}}
            row={name:{j:sum(v*base[g][j] for g,v in w.items())/D for j in ['r','e','net']} for name,w in weights().items()}
            vec.append(row)
        for arm in weights():
            out.extend(calc([row[arm] for row in vec],n,k,name,arm,ss))
            print(name,arm,round(out[-1]['net_per_input'],4),flush=True)
        if n==40:
            den,h,_=products([x['exact'] for x in vec],20)
            for i,v in enumerate(h):mass.append(dict(s=i,numerator=v,denominator=den,probability=v/den))
        else:
            with open(R/'pilot_sweep.csv',encoding='utf8') as h:y=list(csv.DictReader(h))
            for b in out:
                if b['N']==60 and b['policy'] in ('exact','resize','scalar'):
                    ref=next(r for r in y if r['policy']==b['policy'] and int(r['k'])==30 and int(r['critical'])==b['s'])
                    assert b['net_per_input']==float(ref['expected_net_per_source']) and b['pass_probability']==float(ref['prob_pass'])
    table(R/'value.csv',out);table(R/'pilot_distribution.csv',mass)
if __name__=='__main__':
    assert __debug__
    run()
