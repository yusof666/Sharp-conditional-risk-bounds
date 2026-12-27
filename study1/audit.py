"""Verify the six rules including secondary fixed-list outcomes from numeric data."""
from protocol import *
from check.verify_vertices import score
import numpy as np
def verify():
    r=Path('fresh/results')
    f=load(r/'lock.json');s=load(r/'scored.json');c=load(r/'counts.json')
    a=load(r/'comparison.json')['arms']
    rules={'exact':(130,3,14),'scalar':(130,3,16),'resize':(130,4,16),
           'old_exact':(160,1,9),'old_scalar':(160,1,10),'previous':(160,2,11)}
    log={}
    with (r/'profiles.csv').open(encoding='utf8') as file:
        records={(v['profile'],v['rule']):v for v in csv.DictReader(file)}
    assert len(records)==24
    for key,profile in c.items():
        assert sha(r/(key+'.npz'))==f['ordinal'][key]
        marks=r/('marks_'+key+'.npz')
        assert sha(marks)==s['marks'][key]
        with np.load(marks,allow_pickle=False) as h:
            z=''.join('0+-'[x] for x in h['sign'][f['scores'][key]['order']])
        assert len(z)==160
        for name,(A,L,u) in rules.items():
            d=Design(A,53,L,u,15,20)
            vals=history_score(d,z[:A]);assert vals==profile[name]
            assert (vals['r'],vals['e'],vals['net'])==score(z[:A],A,53,L,u,15,20)
            row=records[key,name]
            assert [int(row[t]) for t in ('A','L','u')]==[A,L,u]
            for k,v in vals.items():assert float(row[k])==v/d.den
            assert float(row['conditional'])==vals['e']/vals['r']
            mask=f['pos'][key.rsplit('_',1)[0]][str(A)]
            g=h=G=H=w=v=x=y=0
            for i,m in enumerate(z[:A]):
                if i in mask:g+=m=='+';h+=m=='-'
                else:G+=m=='+';H+=m=='-'
                if g>=u and h<=L and i+1-sum(j<=i for j in mask)>=20:
                    w,v,x,y=i+1,G-H,H,int(G<=H or H>15)
            assert [int(row['first_'+k]) for k in ('width','net','harm','unsafe')]==[w,v,x,y]
            log[key+'_'+name]=v
    for name,(A,L,u) in rules.items():
        D=comb(A,53);arr=[t[name] for t in c.values()]
        for k in arr[0]:assert a[name][k]==sum(v[k] for v in arr)/(4*D)
        assert a[name]['conditional']==sum(v['e'] for v in arr)/sum(v['r'] for v in arr)
        assert a[name]['first_net']==sum(log[key+'_'+name] for key in c)/4
    x=load('results/shift.json');y=load('check/contrast.json')
    assert x['loss']==-y['numerator'] and x['den']==y['denominator']
    print('All 24 fixed-list cells, first outcomes, arm summaries and loss extrema matched.')
if __name__=='__main__':
    assert __debug__
    verify()
