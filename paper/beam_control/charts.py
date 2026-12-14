"""Plot computed data in vector PDF for TeX and in PNG for Markdown."""
from pathlib import Path
import csv, subprocess
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
root=Path(__file__).resolve().parent
out=root/'figures'
pdfmetrics.registerFont(TTFont('R','C:/Windows/Fonts/msyh.ttc'))
pdfmetrics.registerFont(TTFont('B','C:/Windows/Fonts/msyhbd.ttc'))
ink,mut,green,blue,red,gray,bg='#152F43','#415B6B','#006C61','#245E9A','#A54517','#CED9DF','#EDF3F5'
def read(name):
    with (root/'data'/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))
def start(name,title,h):
    global c,dest
    dest=out/name
    c=canvas.Canvas(str(dest)+'.pdf',pagesize=(540,h))
    c.setTitle(title)
def end():
    c.save()
    subprocess.run(['pdftoppm','-scale-to','1500','-png','-singlefile',str(dest)+'.pdf',str(dest)],check=True)
def label(x,y,s,col=ink,size=11,b=False,align=0):
    c.setFillColor(HexColor(col))
    c.setFont('B' if b else 'R',size)
    [c.drawString,c.drawCentredString,c.drawRightString][align](x,y,s)
def line(x,y,u,v,col=gray,w=.7,dash=()):
    c.setDash(list(dash))
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(w)
    c.line(x,y,u,v)
    c.setDash([])
def dot(x,y,col,r=3.3):
    c.setFillColor(HexColor(col))
    c.circle(x,y,r,fill=1,stroke=0)
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col))
    c.rect(x,y,w,h,fill=1,stroke=0)
def forest():
    start('contrast','四维梁的成功率与总成本对照',201)
    d=[t for t in read('pairs.csv') if t['case']=='middle']
    names=['截断 LQR','确定性 MPC','高斯期望 MPC','反馈协方差 MPC','加密网格']
    rect(0,121,538,26,bg);rect(0,65,538,26,bg)
    label(6,180,'对照控制器',ink,12,True)
    for i,nm in enumerate(names):
        label(6,158-28*i,nm,ink,11)
    for col,field,title in [(116,'success','成功率差（百分点）'),(339,'saving','加权总成本降幅（%）')]:
        label(col,180,title,ink,12,True)
        def xx(p):return col+5+(p+10)*5
        for k in (-10,0,10):
            line(xx(k),36,xx(k),173,mut if k==0 else gray,1 if not k else .55)
            label(xx(k),20,str(k),mut,10,False,1)
        for i,row in enumerate(d):
            val,a,b=[float(row[field+q]) for q in ('','_lo','_hi')]
            y=162-28*i
            color=green if a>0 else red if b<0 else mut
            line(xx(a),y,xx(b),y,color,2)
            for t in a,b:line(xx(t),y-4,xx(t),y+4,color,1.2)
            dot(xx(val),y,color)
            label(col+193,y-4,format(val,'+.3f' if abs(val)<.01 else '+.2f'),color,11,True,2)
    label(270,2,'正值表示神经 HJB 占优，负值表示对照占优。横线为校正区间。',mut,10,False,1)
    end()
def trace():
    start('trace','同一扰动下第二截面与下沿的距离',194)
    raw=read('trace.csv')[80:93]
    X=lambda i:56+37.5*(i-80)
    Y=lambda z:138+2950*z
    label(6,178,'相对下沿的超限量',ink,11,True)
    for name,x,col in [('神经 HJB',201,green),('高斯期望 MPC',308,blue)]:
        line(x,182,x+20,182,col,2.3,() if col==green else (4,2))
        label(x+26,178,name,col,10,True)
    rect(56,138,450,22,'#FDEFE6')
    for p in [0,-.01,-.02,-.03]:
        line(56,Y(p),506,Y(p),red if p==0 else gray,1)
        label(49,Y(p)-3.5,'0' if p==0 else f'{p:.2f}',mut,10,False,2)
    for j in (80,88):
        line(X(j),29,X(j),160,mut,.9,(3,2))
        label(X(j),14,f'{j*.15/8:.2f}  决策',mut,10,True,1)
    label(506,14,'时间',mut,10,False,2)
    label(64,146,'越界',red,10,True)
    for key,col in [('gauss',blue),('neural',green)]:
        pts=[(X(int(a['index'])),Y(float(a[key]))) for a in raw]
        for (x,y),(xx,yy) in zip(pts,pts[1:]):
            line(x,y,xx,yy,col,2.1,() if key=='neural' else (5,2))
        for x,y in pts:dot(x,y,red if y>138 else col,2.9)
    label(281,155,'+0.00241',red,10,True,1)
    label(281,90,'高斯期望 MPC 全程未越界',blue,10,False,1)
    end()
def speed():
    start('latency','两次计时的中位数与第 95 百分位',159)
    label(3,140,'单状态调用',ink,11,True)
    label(389,140,'中位数',ink,11,True,2);label(465,140,'P95',ink,11,True,2)
    label(538,140,'单位 ms',mut,10,False,2)
    d=['N_128_0_0.006','M_512_2_0.018','merged_M_512_2_0.018']
    y=121
    for name,key in [('主计时','time.csv'),('复测','recheck.csv')]:
        rows={r['method']:r for r in read(key) if r['trial']=='-1'}
        label(3,y-4,name,mut,10,True)
        for j,tag in enumerate(d):
            if tag not in rows:continue
            color=green if j==0 else blue
            a,b=[float(rows[tag][k]) for k in ('median_ms','p95_ms')]
            label(53,y-4,['神经 HJB','情景 MPC','MPC 合并计算'][j],color,10.6,True)
            line(152,y,152+b*22,y,color,1)
            line(152+b*22,y-4,152+b*22,y+4,color,1.4)
            rect(152,y-4.5,a*22,9,color)
            label(389,y-4,f'{a:.3f}',ink,11,True,2);label(465,y-4,f'{b:.3f}',ink,11,False,2)
            y-=22
        if name=='主计时':
            line(0,y+11,538,y+11)
            y-=6
    end()
if __name__=='__main__':
    forest()
    trace()
    speed()
