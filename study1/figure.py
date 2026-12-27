"""Draw a standalone research chart from the rational frontier and locked outcomes."""
from protocol import *
from html import escape
from xml.etree import ElementTree as ET
ink='#163448'; axis='#455d6b'; green='#007368'; clay='#a34428'; grid='#dbe4e7'
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="655" viewBox="0 0 1260 655" role="img" aria-labelledby="tt dd">',
   '<title id="tt">审核放行后，哪些风险能控制？</title>',
   '<desc id="dd">左图为原门的最坏条件误放率，右图为四组新题中联合校准与标量校准的净增差及篇章重抽区间。</desc>',
   '<rect width="1260" height="655" fill="#fbfcfc"/>',
   '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
def txt(x,y,t,size=16,c=axis,anchor='start',weight=400):
    s.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{c}" font-size="{size}" font-weight="{weight}">{escape(t)}</text>')
def line(x,y,u,v,color=grid,w=1,dash=''):
    s.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
def dot(x,y,c,r=5):
    s.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}" stroke="#fbfcfc" stroke-width="1.5"/>')
def curve(ps,c):
    pts=' '.join(f'{x:.3f},{y:.3f}' for x,y in ps)
    s.append(f'<polyline fill="none" stroke="{c}" stroke-width="3.6" points="{pts}"/>')
txt(44,47,'放行后的误放风险与自动净增',30,ink,weight=700)
txt(44,82,'每批 8,001 题   /   回查 2,000 次   /   排序后取 130 项   /   均匀抽审 53 项   /   已审答案不计入净增',17)
line(44,109,1216,109,ink,1.4)
txt(44,151,'01   原门达到 5% 条件上限需要多高的放行率？',22,ink,weight=700)
txt(661,151,'02   门槛从 16 降至 14，平均多改对多少题？',22,ink,weight=700)
txt(44,184,'原门允许已审改错 4 项，至少改对 16 项',16)
txt(661,184,'两种校准均允许已审改错 3 项，假定放行率至少 50%',16)
x=lambda p:96+470*(p-.4)/.6
y=lambda p:480-234*(p-.02)/.10
z=load('results/vertices.json')['resize']
V=[Vertex(w['R'],w['E'],w['history']) for w in z['vertices']]
D=z['den'];base=z['direct']/D
for i in (2,4,5,6,8,10,12):
    yy=y(i/100);line(96,yy,566,yy,ink if i==5 else grid,1.2,'5 5' if i==5 else '')
    txt(80,yy+5,f'{i}%',15,ink if i==5 else axis,'end',700 if i==5 else 400)
for j in range(40,101,10):
    xx=x(j/100);line(xx,480,xx,486,axis);txt(xx,508,f'{j}%',15,axis,'middle')
txt(96,228,'最坏条件误放率',15,ink)
line(244,220,268,220,clay,3.6);txt(276,226,'同时界 ÷ 放行率',15,clay)
line(425,220,449,220,green,3.6);txt(457,226,'联合上界',15,green)
ps=[Fraction(i,500) for i in range(200,501)]
curve([(x(float(t)),y(base/float(t))) for t in ps],clay)
curve([(x(float(t)),y(float(at(V,t*D)[0]))) for t in ps],green)
for val,c,offset in [(float(need(V)),green,28),(base/.05,clay,-18)]:
    xx=x(val);yy=y(.05);line(xx,yy,xx,480,c,1.2,'3 4')
    dot(xx,yy,c,5.8);txt(xx-9 if c==green else xx+2,yy+offset,f'{val*100:.2f}%',16,c,'end' if c==green else 'start',700)
txt(331,546,'外部给定的最低边际放行率',16,ink,'middle')
line(614,136,614,554,grid,1.2)
t=lambda n:830+71*n
for i in range(5):
    xx=t(i);line(xx,245,xx,480,axis if not i else grid,1.2)
    txt(xx,508,str(i),15,axis,'middle')
dot(834,221,green);txt(848,226,'全审核平均',15,green)
line(964,221,1001,221,axis,2.2);txt(1012,226,'篇章重抽区间',15)
c=load('fresh/results/comparison.json')
a=load('fresh/results/counts.json')
for j,(k,label) in enumerate([('test_new_q17','RACE · Qwen'),('test_new_phi','RACE · Phi'),
                               ('test_ext_q17','Cosmos · Qwen'),('test_ext_phi','Cosmos · Phi'),('all','四组等权')]):
    yy=260+j*50
    if k=='all':
        d=c['difference'];lo,_,hi=c['paired_percentile'];line(661,435,1210,435,grid,1)
    else:
        d=(a[k]['exact']['net']-a[k]['scalar']['net'])/D;lo,_,hi=c['intervals'][k]
    col=ink if j==4 else green
    txt(661,yy+6,label,16,ink,weight=700 if j==4 else 400)
    line(t(lo),yy,t(hi),yy,col,2.6)
    for f in [lo,hi]:line(t(f),yy-6,t(f),yy+6,col,1.7)
    dot(t(d),yy,col,6.5)
    txt(1210,yy+6,f'+{d:.2f}',17,col,'end',700)
txt(990,546,'每批自动净增差（题）',16,ink,'middle')
line(44,571,1216,571,grid,1.5)
txt(44,605,'误放指放行后未审部分的净增非正，或改错超过 15 题。图中放行率下限须另有依据，一次抽审无法确认。',16)
txt(44,633,'新题来自两个已研究语料。区间为按篇章配对重抽 2,000 次的 2.5% 至 97.5% 分位数，仅描述稳定性。',16)
s.append('</g></svg>')
data='\n'.join(s);ET.fromstring(data)
Path('results/overview.svg').write_text(data,encoding='utf8',newline='\n')
