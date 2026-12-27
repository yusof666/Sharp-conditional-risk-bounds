"""Recompute every secondary QA policy from anonymous signs and schedule."""
import sys, csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'fresh'))
import transfer as tr
from compare import *
def run():
    tr.B=Path('baseline')
    if (R/'extra.json').exists():
        data=load(R/'extra.json')
    else:
        from archive import extra
        data=extra()
    f=load('fresh/results/lock.json')
    with open('fresh/results/alternate.csv',encoding='utf8') as g:
        table={(r['profile'],r['condition'],r['policy']):r for r in csv.DictReader(g)}
    assert len(table)==64
    for i,k in enumerate(('sciq_q17','sciq_phi','logiqa_q17','logiqa_phi')):
        for mode,x in data[k].items():
            z=x['z']
            assert len(z)==min(A,x['available'])
            vals=evaluate(z)
            for arm,w in tr.policies().items():
                r=table[k,mode,arm]
                assert int(r['calls'])==x['calls'] and int(r['available'])==x['available'] and int(r['tokens'])==x['read_tokens']
                gate=tr.sample(w,i)
                assert gate==r['first']
                L,u=tr.rules[gate]
                width,net,h,bad=tr.first([{'0':0,'+':1,'-':-1}[v] for v in z],f['pos'][k.split('_')[0]],L,u)
                assert [int(r[u]) for u in ('width','first_net','first_bad')]==[width,net,bad]
                if arm in vals:
                    c=vals[arm]
                elif len(z)<A:c=dict.fromkeys(('r','e','net','gain','harm'),0)
                else:c={k:F(v,D) for k,v in history_score(Design(A,a,L,u,q,m),z).items()}
                for j in ('r','e','net','gain','harm'):assert float(r[j])==float(c[j])
                if c['r']:assert float(r['conditional'])==float(c['e']/c['r'])
                else:assert r['conditional']==''
                assert int(r['premise'])==int(2*c['r']>=1)
    with open('fresh/results/altall.csv',encoding='utf8') as g:
        for row in csv.DictReader(g):
            v=[x for (k,t,arm),x in table.items() if row['condition']==t and row['arm']==arm]
            assert len(v)==4 and sum(int(x['premise']) for x in v)==int(row['valid'])
            for j in ('r','e','net','gain','harm','calls','tokens'):
                assert abs(sum(float(y[j]) for y in v)/4-float(row[j]))<1e-12
    print('Secondary request and mixture checks passed for 64 cells.')
if __name__=='__main__':
    assert __debug__
    run()
