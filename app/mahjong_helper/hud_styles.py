"""Additional HUD silhouettes and charts. All inherit the user's colors."""
from math import cos, sin, pi
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QColor, QPolygonF, QPen, QLinearGradient, QPainterPath

STYLES = dict(rush='ドパガキ', fever='ウルトラドパガキ', minimal='モダン',
              glass='グラスモーフィズム', iso='アイソメトリック', bold='ブルータリズム',
              steam='スチームパンク', cute='キュート', cat='猫')


def tint(color,alpha):
    col = QColor(color)
    col.setAlpha(alpha)
    return col


def polygon(p,points):
    p.drawPolygon(QPolygonF([QPointF(x,y) for x,y in points]))


def gear(p,x,y,r,a):
    p.save()
    p.translate(x,y)
    p.setPen(QPen(QColor(a),1.1))
    p.setBrush(tint(a,48))
    polygon(p,[(cos(i*pi/16)*r*k,sin(i*pi/16)*r*k) for i in range(32)
               for k in [1 if i%4<2 else .72]])
    p.drawEllipse(QPointF(),r*.4,r*.4)
    p.restore()


def cat_frame(p,w,h,color,control):
    # Ears share the top contour. Reserve space inside the drag rectangle.
    top = 10 if control else min(23, round(h*.19))
    r = min(18,(h-top)/2)
    base = 2.1*top
    edge = 5
    outline = QPainterPath(QPointF(2,top+r))
    outline.quadTo(2,top+3,edge,top)
    outline.cubicTo(edge+1,top*.65,edge+2,1,edge+top*.45,1)
    outline.quadTo(edge+top*.85,1,edge+base,top)
    outline.lineTo(w-edge-base,top)
    outline.quadTo(w-edge-top*.85,1,w-edge-top*.45,1)
    outline.cubicTo(w-edge-2,1,w-edge-1,top*.65,w-edge,top)
    outline.quadTo(w-2,top+3,w-2,top+r)
    outline.lineTo(w-2,h-2-r)
    outline.quadTo(w-2,h-2,w-2-r,h-2)
    outline.lineTo(2+r,h-2)
    outline.quadTo(2,h-2,2,h-2-r)
    outline.closeSubpath()
    p.setPen(QPen(QColor(color),1.6))
    p.drawPath(outline)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(tint(color,155))
    for side in (1,-1):
        p.save()
        p.translate(edge if side==1 else w-edge,0)
        p.scale(side*top,top)
        ear=QPainterPath(QPointF(.29,1.03))
        ear.quadTo(.41,.31,.56,.31)
        ear.quadTo(.8,.35,1.51,.94)
        ear.quadTo(.86,.89,.29,1.03)
        p.drawPath(ear)
        p.restore()
    p.translate(3,top)
    p.scale((w-6)/w,(h-top-2)/h)


def panel(p,style,w,h,a,b,right,control=False):
    """Paint the frame, then map the content into its usable area."""
    bg = p.brush().color()
    p.setPen(QPen(QColor(a),1.2))
    if style in ('rush','fever'):
        ultra = style=='fever'
        for layer in range(3 if ultra else 2):
            d=2+layer*3
            p.setPen(QPen(QColor(a if layer%2==0 else b),2))
            polygon(p,[(d,12+d),(18+d,d),(w-5-d,d),(w-d,h-13-d),(w-19-d,h-d),(d,h-d)])
            p.setBrush(Qt.BrushStyle.NoBrush)
        if ultra:
            p.save()
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(tint(b,45))
            for i in range(20):
                angle=i*pi/10
                polygon(p,[(w/2,h/2),*((w/2+.43*w*cos(t),h/2+.4*h*sin(t)) for t in (angle,angle+.12))])
            p.restore()
            for x in range(22,w-18,9):
                p.fillRect(x,2,5,3,QColor(b if x%2 else a))
                p.fillRect(x,h-5,5,3,QColor(a if x%2 else b))
        if control:
            return
        d=9 if ultra else 6
        p.translate(d,d)
        p.scale((w-2*d)/w,(h-2*d)/h)
    elif style=='minimal':
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(0,0,w,h),7,7)
        p.fillRect(1,8,2,h-16,QColor(a))
    elif style=='glass':
        grad=QLinearGradient(0,0,w,h)
        grad.setColorAt(0,tint('#ffffff',min(150,bg.alpha()+28)))
        grad.setColorAt(.46,tint(a,bg.alpha()//2))
        grad.setColorAt(.48,bg)
        grad.setColorAt(1,tint(b,bg.alpha()//2))
        p.setBrush(grad)
        p.setPen(QPen(tint('#ffffff',165),1.2))
        p.drawRoundedRect(QRectF(1,1,w-2,h-2),17,17)
        p.setPen(QPen(tint(a,150),1))
        p.drawLine(19,4,w//2,4)
    elif style=='iso':
        dx=-8 if right else 8
        left=9 if right else 1
        end=left+w-10
        p.setBrush(tint(a,115))
        polygon(p,[(left,h-8),(end,h-8),(end+dx,h-1),(left+dx,h-1)])
        side=left if right else end
        p.setBrush(tint(b,130))
        polygon(p,[(side,1),(side+dx,8),(side+dx,h-1),(side,h-8)])
        p.setBrush(bg)
        p.drawRect(QRectF(left,1,w-10,h-9))
        p.translate(left,0)
        p.scale((w-10)/w,(h-8)/h)
    elif style=='bold':
        p.fillRect(6,6,w-6,h-6,QColor(a))
        p.fillRect(2,2,w-9,h-9,QColor('#0c1015'))
        p.setPen(QPen(QColor(a),3))
        p.drawRect(QRectF(2,2,w-10,h-10))
        p.translate(3,3)
        p.scale((w-12)/w,(h-12)/h)
    elif style=='steam':
        p.drawRoundedRect(QRectF(6,2,w-12,h-4),10,10)
        for x,y,r in ((11,h-13,10),(w-11,12,10),(w-23,6,5)):
            gear(p,x,y,r,a)
        p.translate(12,4)
        p.scale((w-24)/w,(h-8)/h)
    elif style=='cat':
        cat_frame(p,w,h,a,control)
    else:
        p.drawRoundedRect(QRectF(2,2,w-4,h-4),17,17)
        x=w-18 if right else 18
        p.save()
        p.translate(x,h/2)
        p.setBrush(tint(a,60))
        polygon(p,[(0,10),(-10,0),(-10,-6),(-5,-9),(0,-5),(5,-9),(10,-6),(10,0)])
        p.restore()
        p.translate(4 if right else 32,3)
        p.scale((w-36)/w,(h-6)/h)


def control(p,style,on,color,right,text):
    p.setBrush(QColor('#bd101924'))
    panel(p,style,146,38,color,color,right,True)
    if style in ('rush','fever'):
        text(p,73,24,'★ AUTO ON ★' if on else '▶ AUTO OFF',13,color,True)
    elif style=='minimal':
        text(p,12,24,'AUTO',15,color)
        p.setBrush(tint(color,100 if on else 30))
        p.drawRoundedRect(QRectF(91,8,44,22),11,11)
        p.setBrush(QColor(color))
        p.drawEllipse(QPointF(124 if on else 102,19),8,8)
    else:
        p.setPen(QPen(QColor(color),1.6))
        p.setBrush(QColor(color) if on else Qt.BrushStyle.NoBrush)
        if style in ('iso','bold'):
            p.drawRect(QRectF(15,12,14,14))
        else:
            p.drawEllipse(QPointF(21,19),6,6)
        text(p,82,25,'AUTO  ON' if on else 'AUTO OFF',16,color,True)


def bars(p,style,levels,w,h,a,b):
    size = (w-22)/len(levels)
    for i,v in enumerate(levels):
        x=11+i*size
        height=2+(h-23)*v
        y=h-10-height
        hue = b if v>.76 else a
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(hue))
        if style=='fever':
            for j in range(1+int(height/7)):
                p.setBrush(QColor(a if j%2==0 else b))
                cy=h-14-j*7
                polygon(p,[(x,cy),(x+size/2,cy-4),(x+size,cy),(x+size/2,cy+3)])
        elif style in ('rush','steam'):
            for j in range(1+int(height/6)):
                p.fillRect(QRectF(x,h-14-j*6,size-2,4),QColor(b if j%3==2 else hue))
        elif style=='iso':
            p.drawRect(QRectF(x,y,size-2,height))
            p.setBrush(tint(b,180))
            polygon(p,[(x,y),(x+2,y-3),(x+size,y-3),(x+size-2,y)])
        elif style in ('cute','cat'):
            p.drawEllipse(QPointF(x+size/2,y),size*.38,size*.38)
            p.fillRect(QRectF(x+size/2-1,y,2,height),tint(hue,130))
        else:
            r=0 if style=='bold' else 3
            p.drawRoundedRect(QRectF(x,y,size-2,height),r,r)
