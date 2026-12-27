"""Deterministic joint gate optimum at the two specified floors, training only.

--solve first generates the witnesses using the original IJAR01 algorithm.
Without arguments, checks just those witnesses with the independent recursion.
"""
from verify import ROOT,F,G,DEN,A,a,q,m,read,values,support
from pathlib import Path
import sys,json

def generate(rows):
    sys.path.insert(0,str(ROOT.parents[1]/'ijar01'))
    from protocol import Design, Oracle, hull, at
    result={}
    for rho in [F(1,2),F(3,4)]:
        examined=[]
        for row in rows:
            if row['r']<rho*6*DEN:continue
            d=Design(A,a,row['L'],row['u'],q,m)
            val,s,x,y=at(hull(Oracle(d)),rho*DEN)
            examined.append(dict(L=d.L,u=d.u,conditional=str(val),slope=str(s),left=x.z,right=y.z,
                                 conditional_rate=float(val),train_net=row['value']/(6*DEN),
                                 train_release=row['r']/(6*DEN)))
            if val<=G:break
        result[str(rho)]=examined
    (ROOT/'deterministic.json').write_text(json.dumps(result,indent=1)+'\n',encoding='utf8',newline='\n')

def check(rows):
    out=read('deterministic.json')
    for rho in [F(1,2),F(3,4)]:
        items=out[str(rho)]
        eligible=[r for r in rows if r['r']>=rho*6*DEN]
        assert 1<=len(items)<=len(eligible)
        for i,x in enumerate(items):
            r=eligible[i]
            key=x['L'],x['u']
            assert key==(r['L'],r['u'])
            c=F(x['conditional'])
            s=F(x['slope'])
            assert x['conditional_rate']==float(c)
            assert x['train_net']==r['value']/(6*DEN)
            assert x['train_release']==r['r']/(6*DEN)
            # Reach the envelope at the required floor and match its support.
            r0,e0,_=values(x['left'])[key]
            r1,e1,_=values(x['right'])[key]
            assert r0<=rho*DEN<=r1 and r0<r1
            assert e0-s*r0==e1-s*r1==(c-s)*rho*DEN
            assert support({key:F(1)},s)==(c-s)*rho
            assert (c<=G)==(i==len(items)-1)
        print(rho,'winner',key,float(c))

if __name__=='__main__':
    if not __debug__:raise ValueError('Enable assertions')
    rows=sorted(read('grid.json'),key=lambda g:(-g['value'],g['L'],-g['u']))
    if '--solve' in sys.argv:generate(rows)
    check(rows)
