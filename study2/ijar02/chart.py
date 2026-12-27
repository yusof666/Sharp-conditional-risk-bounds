"""Recreate the research chart using only recorded numeric tables."""
from pathlib import Path
import json,csv
from xml.etree import ElementTree
from html import escape
def load(p):return json.loads(Path(p).read_bytes())
def rows(p):
    with open(p,encoding='utf8') as h:return list(csv.DictReader(h))
ink='#103349';sub='#425c6a';rule='#cfdee2';green='#006d69';rust='#ad4124';grey='#91acbb';bg='#fafcfc'
o=['<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="735" viewBox="0 0 1320 735" role="img" aria-labelledby="title">',
   '<title id="title">在真实数据中检验放行率下限和条件误放风险</title>',
   '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
def rect(x,y,w,h,c):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def line(x,y,u,v,c=rule,w=1,d='none'):
    o.append(f'<line x1="{x}" x2="{u}" y1="{y}" y2="{v}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{d}"/>')
def text(x,y,s,n=17,c=sub,b=400,a='start'):
    o.append(f'<text x="{x}" y="{y}" fill="{c}" font-weight="{b}" text-anchor="{a}" font-size="{n}">{escape(s)}</text>')
rect(0,0,1320,735,bg)
text(44,54,'放行率不足时，条件误放风险会怎样变化？',31,ink,700)
text(44,94,'每张列表取前 130 个改答，均匀抽审 53 个。联合门要求已审改对至少 14 个、改错至多 3 个。',18)
line(44,122,1276,122,ink,1.3)
line(658,147,658,604)
text(44,169,'01    新语料上的四组结果',23,ink,700)
text(44,202,'放行率下限为 50% 时，条件误放率的理论上限为 4.986%。',16)
text(692,169,'02    独立时间留出的认证代价',23,ink,700)
text(692,202,'40 批中随机抽 20 批。灰色表示拒绝，绿色表示通过。',16)
text(44,252,'任务与接收模型',16,ink,600)
text(270,252,'放行率',16,ink,600)
text(617,252,'条件误放率',16,ink,600,'end')
line(44,270,618,270)
x=216;w=218
rr=[r for r in rows('fresh/results/profiles.csv') if r['arm']=='exact']
for j,(r,lab) in enumerate(zip(rr,['SciQ · Qwen','SciQ · Phi','LogiQA · Qwen','LogiQA · Phi'],strict=True)):
    y=302+55*j;v=float(r['r']);c=green if v>=.50 else rust
    text(44,y+6,lab,17,ink)
    rect(x,y-6,w,12,'#e3ebee')
    rect(x,y-6,w*v,12,c)
    text(514,y+6,f'{100*v:.2f}%',16,c,600,'end')
    u=r['conditional']
    text(618,y+6,'未放行' if not u else f'{float(u)*100:.2f}%',17,rust if u and float(u)>.05 else ink,600,'end')
line(x+w/2,280,x+w/2,487,ink,1.3,'4 4')
text(x+w/2,511,'50% 下限',15,sub,400,'middle')
line(44,531,618,531)
text(44,560,'LogiQA × Phi 的无条件误放率为 2.54%。',17,ink,600)
text(44,591,'只看放行批次，误放率升至 92.93%。SciQ × Phi 候选不足。',16)
dist=[float(v['probability']) for v in rows('results/pilot_distribution.csv')]
d=load('results/temporal.json');decision=load('holdout/results/decision.json')
s=decision['threshold'];k=d['pilot'];assert s==16 and k==13
f=lambda j:758+24*j
g=lambda y:469-935*y
for l in (0,.05,.10,.15,.20):
    y=g(l);line(741,y,1253,y);text(729,y+5,f'{l*100:.0f}%',15,sub,400,'end')
for j,p in enumerate(dist):
    rect(f(j)-8,g(p),16,469-g(p),green if j>=s else rust if j==k else grey)
    if not j%2 or j==k:text(f(j),494,str(j),14,rust if j==k else sub,600 if j==k else 400,'middle')
bound=f(s)-12;line(bound,251,bound,472,green,1.4,'4 3')
text(bound+9,246,'16 批通过',16,green,600)
text(f(k)-17,g(dist[k])-16,'首抽 13 批',16,rust,600,'end')
line(f(k)-12,g(dist[k])-21,f(k),g(dist[k])-6,rust,1.2)
text(999,518,'试点中放行的批数',15,sub,400,'middle')
line(692,531,1276,531)
text(692,560,f'精确通过率 {100*sum(dist[s:]):.2f}%　 ·　 拒绝率 {100*sum(dist[:s]):.2f}%',17,ink,600)
text(692,591,f'首抽拒绝。余下 20 批若执行，预期可净改对 {d["expected_target_total"]:.1f} 条。',16)
line(44,625,1276,625,ink,1.2)
text(44,662,'误放按批次计，指未审净增非正或未审改错超过 15 条。两图均按自动执行的未审改答评分。',16)
text(44,696,'右图穷尽固定 40 批的随机分割与抽审概率。单次试点无法代表总体功效，图中预期收益未实际获得。',16)
o.append('</g></svg>')
v='\n'.join(o)
ElementTree.fromstring(v)
Path('results/summary.svg').write_text(v,encoding='utf8',newline='\n')
