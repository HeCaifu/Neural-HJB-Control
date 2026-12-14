"""Vector diagrams of the two simulated controllers. Run with Python, ReportLab and Poppler."""
from pathlib import Path
import subprocess
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

here = Path(__file__).resolve().parent / 'figures'
here.mkdir(exist_ok=True)
for face, file in [('R','msyh'),('B','msyhbd')]:
    pdfmetrics.registerFont(TTFont(face, 'C:/Windows/Fonts/'+file+'.ttc'))
ink, line, teal = '#103453', '#304F6E', '#00695E'

def draw(peak):
    base = here / ('loop_peak' if peak else 'loop_fixed')
    c = canvas.Canvas(str(base)+'.pdf', pagesize=(552,185))
    c.setTitle('完整行程反馈' if peak else '固定行程反馈')

    def label(x,y,t,size=10,font='R',color=ink):
        c.setFillColor(HexColor(color))
        c.setFont(font,size)
        assert pdfmetrics.stringWidth(t,font,size)<(198 if y < 60 else 135),t
        c.drawCentredString(x,y-size*.36,t)

    def box(x,y,w,h,t,b='',hl=False):
        col = teal if hl else ink
        c.setLineWidth(1.15)
        c.setStrokeColor(HexColor(col))
        c.setFillColor(HexColor('#E1F6F0' if hl else '#F2F6FA'))
        c.rect(x-w/2,y-h/2,w,h,stroke=1,fill=1)
        label(x,y+(9 if b else 0),t,11.5,'B',col)
        if b: label(x,y-9,b,10,'R',col)

    def arrow(x,y,X,Y,col=line):
        a = complex(X-x,Y-y)
        e = a/abs(a)
        c.setStrokeColor(HexColor(col))
        c.setFillColor(HexColor(col))
        c.setLineWidth(1.35)
        c.line(x,y,X,Y)
        q=c.beginPath()
        q.moveTo(X,Y)
        for side in [1,-1]:
            v = complex(X,Y)-6*e+side*2.7j*e
            q.lineTo(v.real,v.imag)
        q.close()
        c.drawPath(q,stroke=0,fill=1)

    box(63,94,118,50,'当前观测','八维状态与历史峰值' if peak else '两阶位移和速度')
    box(210,94,128,50,'单段预测与估价','段内费用＋后续价值' if peak else '计算期望成本的导数',True)
    box(360,94,120,50,'张力指令','比较 25 档平均成本' if peak else '限幅内一维搜索')
    box(489,94,104,50,'柔性长梁','保持张力一段')
    arrow(122,94,146,94)
    arrow(274,94,300,94)
    arrow(420,94,437,94)
    box(210,163,136,32,'离线训练的价值网络',hl=True)
    arrow(210,147,210,119,teal)
    label(489,161,'实际扰动',11.5,'B')
    arrow(489,148,489,119)
    box(489,28,104,36,'段内监测')
    box(63,28,118,36,'更新状态和峰值' if peak else '更新状态')
    arrow(489,69,489,46)
    arrow(437,28,122,28)
    label(276,43,'前四阶状态与八次低阶净空读数' if peak else '段末模态位移与速度',11)
    arrow(63,46,63,69)
    c.save()
    subprocess.run(['pdftoppm','-scale-to','1550','-png','-singlefile',str(base)+'.pdf',str(base)],check=True)

if __name__=='__main__':
    draw(False)
    draw(True)
