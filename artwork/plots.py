"""Vector plots for the article. Run under Python with reportlab.
Use --refresh in the study directory to extract coordinates from the audited tables.
The default reads the portable plot-input.json in this directory.
"""
import csv, json, sys
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

here = Path(__file__).resolve().parent
(here/'figures').mkdir(exist_ok=True)
root = here.parent
inputs = here / "plot-input.json"
if "--refresh" in sys.argv:
    vertices = json.loads((root.parent/"ijar01/results/vertices.json").read_bytes())
    calibration = json.loads((root.parent/"ijar01/results/calibration.json").read_bytes())
    gates = [d for d in calibration if d['design']['A']==130 and d['design']['L']==3
             and d['design']['u'] in (14,16) and d['rho']=='1/2']+[vertices["resize"]]
    def rows(file):
        with open(root/"results"/file,encoding="utf8") as f:
            return list(csv.DictReader(f))
    data = {"hulls": {str(d['design']['u'])+'_'+str(d['design']['L']):
            [[v['R']/d['den'],v['E']/d['den']] for v in d['vertices']] for d in gates},
            "distribution": [float(r['probability']) for r in rows('pilot_distribution.csv')],
            "cost": [[int(r['s'])]+[float(r[k]) for k in ['pilot_loss','rejection_loss','net_per_input']]
                     for r in rows('value.csv') if r['stage']=='temporal' and r['policy']=='exact']}
    inputs.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
data = json.loads(inputs.read_bytes())
assert abs(sum(data['distribution'])-1)<1e-12
assert len(data['hulls'])==3 and len(data['distribution'])==21
assert abs(sum(data['distribution'][16:])-.381445)<.000002
blue,light,gold,ink,gray,pale,axis = '#315F82','#80ABC9','#DB941B','#171C20','#A8B3BB','#E4E9EC','#465461'
fonts = [Path("C:/Windows/Fonts")/name for name in ('times.ttf','timesbd.ttf','timesi.ttf')]
if all(p.exists() for p in fonts):
    for n,p in zip(('R','B','I'),fonts):
        pdfmetrics.registerFont(TTFont(n,str(p)))
    R,B,I='R','B','I'
else:
    R,B,I='Times-Roman','Times-Bold','Times-Italic'
def start(i,w,h,title):
    global c
    c=Canvas(str(here/'figures'/f"Figure_{i}.pdf"),pagesize=(w,h),invariant=1,initialFontName=R)
    c.setTitle(title)
    c.setAuthor('Study figures')
def txt(x,y,s,size=9,col=ink,where='mid',font=None):
    c.setFont(font or R,size)
    c.setFillColor(HexColor(col))
    {'mid':c.drawCentredString,'left':c.drawString,'right':c.drawRightString}[where](x,y,str(s))
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col)); c.rect(x,y,w,h,fill=1,stroke=0)
def line(x,y,X,Y,col=ink,width=.55,dash=()):
    c.setStrokeColor(HexColor(col)); c.setDash(dash); c.setLineWidth(width)
    c.line(x,y,X,Y); c.setDash([])
def plot(pts,col,width=1.25,dash=()):
    c.setStrokeColor(HexColor(col));c.setDash(dash); c.setLineWidth(width)
    g=c.beginPath();g.moveTo(*pts[0])
    for p in pts[1:]:g.lineTo(*p)
    c.drawPath(g);c.setDash([])
def dot(x,y,r,col):
    c.setFillColor(HexColor(col)); c.circle(x,y,r,stroke=0,fill=1)
def vtxt(x,y,s):
    c.saveState();c.translate(x,y);c.rotate(90);txt(0,0,s,9);c.restoreState()
def key(x,y,label,col):
    rect(x,y-1,7,7,col);txt(x+10,y,label,9,where='left')
def axes(x,y,w,h,xmax,ymax,xticks,yticks,xlabel,ylabel,xmin=0):
    X=lambda v:x+(v-xmin)/(xmax-xmin)*w
    Y=lambda v:y+v/ymax*h
    for v in yticks:
        if v:line(x,Y(v),x+w,Y(v),pale,.35)
        line(x-2,Y(v),x,Y(v));txt(x-4,Y(v)-2.8,v,8.2,where='right')
    for v in xticks:
        line(X(v),y-2,X(v),y);txt(X(v),y-10.5,v,8.2)
    line(x,y,x+w,y);line(x,y,x,y+h);line(x+w,y,x+w,y+h);line(x,y+h,x+w,y+h)
    txt(x+w/2,y-23,xlabel,9.2);vtxt(x-21,y+h/2,ylabel)
    return X,Y

start(1,342,110,'Unsafe releases per 100 decisions')
for x,n,tag in [(12,60,'(a)  60 releases'),(188,4,'(b)  4 releases')]:
    for j in range(100):
        xx=x+(j%20)*7.2; yy=90-(j//20)*7.2
        rect(xx,yy,6.1,6.1,gold if j<2 else blue if j<n else pale)
        if j<2:line(xx+.7,yy+.7,xx+5.4,yy+5.4,ink,.66)
    txt(x+71,44,tag,9.5)
key(45,14,'Unsafe release',gold);line(46,14,51,19,ink,.66)
key(135,14,'Safe release',blue);key(218,14,'Abstention',pale)
c.save()

start(2,384,98,'Two reviews of nine proposed changes')
marks=['+','0','+','+','−','0','+','−','+']
txt(4,80,'Position',9,where='left',font=I)
for j in range(9):txt(74+j*25,80,j+1)
txt(325,80,'Repairs');txt(365,80,'Harms')
for k,(name,reviewed) in enumerate([('Review A',[1,3,8,9]),('Review B',[1,4,7,8])]):
    y=50-27*k;txt(4,y,name,9.6,where='left')
    for j,m in enumerate(marks):
        xx=74+j*25
        rect(xx-10,y-6,20,18,gold if j+1 in reviewed else '#DFECF4' if j<7 else pale)
        if j+1 in reviewed:line(xx-9,y-5,xx+9,y-5,ink,.9)
        txt(xx,y-.6,m,11.4,font=B)
    for x,sign in [(325,'+'),(365,'−')]:
        txt(x,y,sum(1 for i,m in enumerate(marks[:7],1) if m==sign and i not in reviewed),10)
line(236.5,13,236.5,71,axis,.85,(3,2))
line(61,72,236,72,blue,1.3)
txt(148,3.5,'Selected prefix',9,blue)
txt(262,3.5,'Excluded',9,axis)
c.save()

start(3,454,175,'Sharp risk bounds under three review rules')
curves=[('14_3',blue,(),'(3, 14)'),('16_3','#2E8271',(5,2),'(3, 16)'),('16_4','#C97F0B',(1.6,1.6),'(4, 16)')]
for n,(keyname,col,style,name) in enumerate(curves):
    x=92+n*102;line(x,166,x+20,166,col,1.55,style);txt(x+25,163,name,9,where='left')
X,Y=axes(33,34,177,113,100,5,[0,20,40,60,80,100],[0,1,2,3,4,5],
         '(a)  Release probability (%)','Joint probability (%)')
line(X(50),Y(0),X(50),Y(5),gray,.8,(3,2))
line(X(0),Y(0),X(100),Y(5),axis,.72,(5,2,1,2))
txt(X(66),Y(2.83),'E = 0.05 R',8.4,axis,'left',I)
for k,col,sty,name in curves:
    vs=data['hulls'][k];plot([(X(100*x),Y(100*y)) for x,y in vs],col,1.4,sty)
    _,(x,y),(_,z)=vs
    dot(X(50),Y(100*(y+(.5-x)*(z-y)/(1-x))),2.1,col)
X,Y=axes(262,34,181,113,100,25,[20,40,60,80,100],[0,5,10,15,20,25],
         '(b)  Minimum release rate (%)','Conditional risk (%)',20)
line(X(50),Y(0),X(50),Y(25),gray,.8,(3,2))
line(X(20),Y(5),X(100),Y(5),axis,.72,(5,2,1,2))
for k,col,sty,name in curves:
    _,(x,y),(_,z)=data['hulls'][k]
    f=lambda v:100*(y+(v-x)*(z-y)/(1-x))/v
    plot([(X(i/5),Y(f(i/500))) for i in range(100,501)],col,1.4,sty)
    dot(X(50),Y(f(.5)),2.1,col)
c.save()

start(4,454,178,'Pilot outcomes and net gain on the temporal holdout')
key(39,164,'Rejected',light);key(126,164,'Certified',blue)
key(275,164,'Retained gain',blue);key(364,164,'Forgone gain',gold)
X,Y=axes(32,34,178,113,20.65,25,[0,4,8,12,16,20],[0,5,10,15,20,25],
         '(a)  Pilot releases','Probability (%)',-.6)
for j,p in enumerate(data['distribution']):
    rect(X(j)-3.2,Y(0)+.2,6.4,max(0,Y(100*p)-Y(0)-.2),blue if j>=16 else light)
line(X(15.5),Y(0),X(15.5),Y(25),axis,.75,(3,2))
txt(X(7),Y(16),'Observed count 13',8.5)
line(X(9.4),Y(15),X(13),Y(12.4),axis)
dot(X(13),Y(12.4),1.25,axis)
X,Y=axes(258,34,184,113,17.6,9,[15,16,17],[0,2,4,6,8],
         '(b)  Required pilot releases','Net gain per initial batch',14.4)
for s,loss,reject,net in data['cost']:
    rect(X(s)-15,Y(0)+.2,30,Y(net)-Y(0)-.2,blue)
    rect(X(s)-15,Y(net),30,Y(net+reject)-Y(net),gold)
    txt(X(s),Y(net/2)-3,f'{net:.2f}',9,'#FFFFFF',font=B)
    txt(X(s),Y(net+reject/2)-3,f'{reject:.2f}',9)
c.save()
