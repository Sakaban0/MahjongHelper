"""Movable, non-activating game dashboard."""
import os
import time
from ctypes import wintypes
from PySide6.QtCore import Qt, QPoint, QPointF, QRectF, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QFont
from PySide6.QtWidgets import QWidget
from . import capture, loopback
from .hud_stats import Stats
from . import hud_styles


def numbers(window, physical):
    panel = getattr(window,'hud',None)
    if not isinstance(panel,Dashboard):
        return physical
    if panel.block_zero:
        if 0 in physical:
            return set()
        panel.block_zero = False
    if panel.latched:
        if physical or any(capture.user.GetAsyncKeyState(k)&0x8000 for k in (27,16,17,18,91,92)):
            panel.stop()
            panel.block_zero = 0 in physical
            return set()
        return {0}
    return physical


def position(rect,size,uv):
    x,y,w,h = rect
    return tuple(a+round(max(0,b-c)*v) for a,b,c,v in zip((x,y),(w,h),size,uv))


from math import sin, cos, pi
from PySide6.QtGui import QPolygonF

CYAN = '#65efff'
MINT = '#72ffbd'
ROSE = '#ff8cde'
GOLD = '#ffd283'
GHOST = '#b3d9ef'
SIZES = dict(line=(236,106),radar=(174,172),wave=(158,158),spectrum=(212,88),
             eta=(194,90),heat=(178,136),cpu=(222,110),history=(222,122),suits=(204,88),auto=(146,38))
NAMES = dict(line='折れ線　認識時間と柄判明率',radar='レーダー　盤面の5指標',
             wave='円形波形　PC再生音',spectrum='周波数バー　PC再生音',
             eta='残り時間予測',heat='取得位置ヒートマップ',cpu='CPU・メモリ・認識時間',history='履歴ログ　直近の操作',suits='牌の内訳　萬・筒・索・字')
THEMES = dict(neon=('サイバー','#65efff','#ff8cde','#071325'),
              sunset=('シンセウェーブ','#ff85dc','#ffbf61','#28093c'),
              jade=('翡翠と金箔','#ffe095','#7fffd2','#02362e'),
              tile=('雀卓・牌枠','#fff3ca','#ff846e','#064933'),
              mech=('電脳・戦術端末','#82faff','#ffaf40','#081c30'),
              retro=('レトロ・真空管','#ffda90','#87ebbe','#361e15'),
              ink=('墨と朱','#fff4d5','#ff7360','#29191b'))


VARIANTS = {
    'auto': ('自動牌','再生パネル','パイロットランプ'),
    'line': ('点棒履歴','双方向バー','記録紙'),
    'radar': ('五枚の牌','同心円','水平メーター'),
    'wave': ('花筒','二重軌道','周波数リボン'),
    'spectrum': ('竹林','ミラー','周波数曲線'),
    'eta': ('残り組数','カウントダウン','卓上時計'),
    'heat': ('雀卓','座標グリッド','ドット地図'),
    'cpu': ('計測牌','負荷モニター','記録紙'),
    'history': ('牌譜','通信履歴','伝票'),
    'suits': ('雀卓の四方','比較バー','集計表'),
}


def designs(key):
    return dict(zip(('classic','table','pulse','radio'),('従来の表示',*(
        f'{style}　{title}' for style,title in zip(('麻雀','サイバー','レトロ'),VARIANTS[key]))))) | hud_styles.STYLES


def palette(design,legacy):
    return THEMES[legacy]


def text(p,x,y,string,size=10,color=GHOST,center=False):
    font = QFont('Consolas')
    font.setPixelSize(size)
    font.setBold(True)
    p.setFont(font)
    if center:
        x -= p.fontMetrics().horizontalAdvance(string)/2
    p.setPen(QColor(0,10,26,210))
    p.drawText(QPointF(x+1,y+1),string)
    p.setPen(QColor(color))
    p.drawText(QPointF(x,y),string)


def stroke(p,color,width=1):
    p.setPen(QPen(QColor(color),width))
    p.setBrush(Qt.BrushStyle.NoBrush)


def bezel(p,theme,w,h,hue,detail):
    p.setPen(QPen(QColor(hue),1.3))
    if theme=='mech':
        points=[(12,1),(w-1,1),(w-1,h-12),(w-12,h-1),(1,h-1),(1,12)]
        p.drawPolygon(QPolygonF([QPointF(x,y) for x,y in points]))
        stroke(p,detail,2)
        for x in range(w-38,w-14,6):
            p.drawLine(x,4,x-3,8)
    elif theme=='tile':
        p.drawRoundedRect(QRectF(1,1,w-2,h-3),6,6)
        stroke(p,hue,2)
        p.drawLine(7,h-1,w-7,h-1)
        stroke(p,detail)
        p.drawRoundedRect(QRectF(4,4,w-8,h-9),3,3)
        for x in (8,w-8):
            for y in (8,h-9):
                p.drawEllipse(QPointF(x,y),2,2)
    else:
        p.drawRoundedRect(QRectF(1,1,w-2,h-2),17,17)
        stroke(p,detail,1)
        for x in range(w//2-18,w//2+19,4):
            p.drawLine(x,h-7,x,h-3)
        for x in (6,w-6):
            p.drawEllipse(QPointF(x,h/2),2,2)


def switch(p,on,accent=CYAN,theme='neon',design='classic',right=False):

    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    if design in hud_styles.STYLES:
        hud_styles.control(p,design,on,accent,right,text)
        return
    if design!='classic':
        draw_control(p,on,accent,design,right)
        return
    hue = accent
    p.setBrush(QColor(4,15,32,192))
    p.setPen(QPen(QColor(hue),1))
    if theme in ('tile','retro','mech'):
        bg=QColor(THEMES[theme][3])
        bg.setAlpha(192)
        p.setBrush(bg)
        bezel(p,theme,146,38,hue,THEMES[theme][2])
    else:
        p.drawRoundedRect(QRectF(1,1,144,36),9,9)
    text(p,11,24,'AUTO  '+('ON' if on else 'OFF'),14,hue)
    stroke(p,hue)
    p.drawRoundedRect(QRectF(97,10,36,18),9,9)
    p.setBrush(QColor(hue))
    p.drawEllipse(QPointF(124 if on else 106,19),5.5,5.5)


class Part:
    def __init__(self,name,position,scale=1):
        self.scale = scale
        self.name,self.position = name,list(position)

    def layout(self,w,h):
        a,b = [round(v*self.scale) for v in SIZES[self.name]]
        return QRectF(*position((0,0,w,h),(a,b),self.position),a,b),None


class Dashboard(QWidget):
    toggle = Signal()

    def __init__(self):
        super().__init__(None,Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint |
                         Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.held = False
        self.designs = {}
        self.theme = "neon"
        self.resize(*SIZES['auto'])
        self.setAccessibleName('オート取得')
        self.pressed = self.latched = self.block_zero = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.parts = []
        self.audio = loopback.Output()
        self.sound = loopback.SILENCE
        self.auto_color = CYAN
        self.audio_enabled = False
        self.clear_data()

    def clear_data(self):
        self.stats = Stats()
        self.history = []
        self.values = self.rates = ()
        self.suits = [0]*4
        self.known = self.total = self.pairs = 0
        self.axes = [0]*5

    def configure(self,settings):
        self.designs = settings.hud_designs.copy()
        self.theme = settings.hud_theme
        self.opacity = settings.hud_opacity/100
        _,self.primary,self.secondary,self.back = THEMES[settings.hud_theme]
        self.colors = settings.hud_colors.copy()
        self.auto_color = self.colors.get('auto',palette(self.designs.get('auto'),self.theme)[1])
        self.resize(*(round(v*settings.hud_sizes.get('auto',100)/100) for v in SIZES['auto']))
        self.audio_enabled = settings.hud_enabled and bool({'wave','spectrum'} & set(settings.hud_charts))
        self.parts = [Part(k,settings.hud_position if k=='line' else settings.hud_positions[k],settings.hud_sizes.get(k,100)/100)
                      for k in SIZES if (settings.hud_auto if k=='auto' else
                                         settings.hud_enabled and k in settings.hud_charts)]

    def nativeEvent(self,event_type,message):
        if os.name=='nt' and wintypes.MSG.from_address(int(message)).message==0x0021:
            return True,3
        return super().nativeEvent(event_type,message)

    def stop(self):
        self.latched = False
        self.update()

    def dismiss(self):
        self.held = False
        self.stop()
        self.pressed = False
        self.hide()

    def sync(self,rect,settings):
        x,y,w,h = rect
        box,_ = next(part for part in self.parts if part.name=='auto').layout(w,h)
        left,top,width,height = box.toRect().getRect()
        if not self.isVisible():
            self.show()
            if os.name=='nt':
                capture.user.SetWindowDisplayAffinity(int(self.winId()),0x11)
        # Client geometry is in native pixels, even at fractional Windows scaling.
        if os.name=='nt':
            capture.user.SetWindowPos(int(self.winId()),-1,x+left,y+top,width,height,0x0010|0x0040)
        else:
            self.setGeometry(x+left,y+top,width,height)

    def observe(self,result,samples,settings=None):
        tiles = result.tiles
        self.total = len(tiles)
        self.known = sum(bool(t.pattern) for t in tiles)
        self.pairs = len(result.pairs)
        self.values = tuple(samples)[-10:]
        n = max(1,self.total)
        self.rates = (*self.rates[-9:],self.known/n)
        held = sum(bool(t.visual.get('stock')) for t in tiles)
        capacity = settings.stock_capacity if settings and settings.stock_regions else 0
        self.axes = [self.known/n,sum(t.state=='取れる' for t in tiles)/n,
                     len({i for pair in result.pairs for i in pair})/n,
                     max(0,1-held/capacity) if capacity else 0,
                     sum(max(0,min(t.confidence,1)) for t in tiles)/n]
        self.suits = [0]*4
        for t in tiles:
            name = t.pattern or ''
            if name.endswith(('萬','万')):
                self.suits[0]+=1
            elif name.endswith('筒'):
                self.suits[1]+=1
            elif name.endswith('索'):
                self.suits[2]+=1
            elif name in ('東','南','西','北','白','發','中','东','发'):
                self.suits[3]+=1

    def mousePressEvent(self,e):
        self.pressed = e.button()==Qt.MouseButton.LeftButton

    def mouseReleaseEvent(self,e):
        if self.pressed and e.button()==Qt.MouseButton.LeftButton and self.rect().contains(e.position().toPoint()):
            self.toggle.emit()
        self.pressed = False

    def paintEvent(self,event):
        p = QPainter(self)
        p.scale(self.width()/146,self.height()/38)
        switch(p,self.latched or self.held,self.auto_color,self.theme,self.designs.get("auto","classic"),
               any(q.name=="auto" and q.position[0]>.5 for q in self.parts))
        p.end()

    def draw(self,p,w,h,preview=False):
        for part in self.parts:
            if part.name=='auto' and not preview:
                continue
            p.save()
            try:
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                rect,_ = part.layout(w,h)
                p.translate(rect.topLeft())
                a,b = SIZES[part.name]
                p.scale(rect.width()/a,rect.height()/b)
                design = self.designs.get(part.name,'classic')
                _,primary,self.secondary,back = palette(design,self.theme)
                self.accent = self.colors.get(part.name,primary)
                if part.name=='auto':
                    switch(p,self.latched or self.held,self.auto_color,self.theme,self.designs.get("auto","classic"),
               any(q.name=="auto" and q.position[0]>.5 for q in self.parts))
                    continue
                p.setPen(Qt.PenStyle.NoPen)
                bg = QColor(back)
                bg.setAlphaF(self.opacity)
                p.setBrush(bg)
                if design!='classic' or part.name in ('cpu','heat','eta'):
                    self.draw_variant(p,part.name,design,a,b,part.position[0]>.5)
                    continue
                if self.theme in ('tile','retro','mech'):
                    bezel(p,self.theme,a,b,self.accent,self.secondary)
                elif part.name in ('wave','radar'):
                    p.drawEllipse(QRectF(3,3,a-6,b-6))
                else:
                    p.drawRoundedRect(QRectF(1,1,a-2,b-2),5,5)
                    stroke(p,self.accent,1.5)
                    for x,y,d in [(1,1,1),(a-1,b-1,-1)]:
                        p.drawLine(x,y,x+14*d,y)
                        p.drawLine(x,y,x,y+9*d)
                getattr(self,'draw_'+part.name)(p,w,h)
            finally:
                p.restore()

    def draw_line(self,p,w,h):
        text(p,10,16,'01 / SCAN',11,self.accent)
        text(p,100,16,'ID',10,self.secondary)
        text(p,120,16,f'{self.known}/{self.total}',11)
        text(p,174,16,f'{self.values[-1]:.0f} ms' if self.values else '-- ms',12,self.accent)
        stroke(p,'#526eceee')
        for y in (28,48,68,88):
            p.drawLine(10,y,226,y)
        for values,hue,peak in [(self.rates,self.secondary,1),(self.values,self.accent,max(100,*self.values,0))]:
            pts = [QPointF(226-24*(len(values)-i-1),88-60*v/peak) for i,v in enumerate(values)]
            if not pts:
                continue
            stroke(p,hue,1.6)
            p.drawPolyline(QPolygonF(pts))
            p.setBrush(QColor(hue))
            for q in pts:
                p.drawEllipse(q,1.5,1.5)
        text(p,10,101,'HISTORY',9)
        text(p,209,101,'NOW',9)

    def draw_radar(self,p,w,h):
        def polar(i,r):
            return QPointF(87+r*sin(i*2*pi/5),86-r*cos(i*2*pi/5))
        stroke(p,'#886eceee')
        for r in (14,28,42,56):
            p.drawPolygon(QPolygonF([polar(i,r) for i in range(5)]))
        for i in range(5):
            p.drawLine(polar(i,0),polar(i,56))
        pts = [polar(i,56*v) for i,v in enumerate(self.axes)]
        stroke(p,self.accent,1.7)
        p.setBrush(QColor('#30'+self.accent[1:]))
        p.drawPolygon(QPolygonF(pts))
        p.setBrush(QColor(self.accent))
        for q in pts:
            p.drawEllipse(q,2,2)
        for i,title in enumerate(('ID','FREE','PAIR','SLOT','SCORE')):
            q = polar(i,70)
            text(p,q.x(),q.y()+4,title,10,GHOST,True)
        text(p,87,161,'02 / VECTOR',10,self.accent,True)

    def draw_wave(self,p,w,h):
        def polar(i,r):
            return QPointF(79+r*sin(i*pi/60),79-r*cos(i*pi/60))
        levels,_,volume = self.sound
        for i,v in enumerate(levels):
            stroke(p,self.accent if i%12 else self.secondary,1.6)
            p.drawLine(polar(i,49),polar(i,52+24*v))
        stroke(p,self.accent,1.6)
        p.drawEllipse(QPointF(79,79),41,41)
        text(p,79,69,'OUTPUT',10,GHOST,True)
        text(p,79,91,'N/A' if self.audio.error else f'{volume:.0%}',20,self.accent,True)

    def draw_spectrum(self,p,w,h):
        text(p,10,16,'SPECTRUM  /  PC',11,self.accent)
        for i,v in enumerate(self.sound[1]):
            n = round(10*v)
            for j in range(n+1):
                p.fillRect(11+i*8,66-5*j,6,3,QColor(self.secondary if j>=8 else self.accent))
        text(p,10,81,'30 Hz',9)
        text(p,164,81,'18 kHz',9)

    def record(self,label,detail):
        captions = {
            'オート開始':'オート開始','オート停止':'オート停止',
            '保有移動を1枚送信':'保有へ送信','保有ペアの盤面1枚を送信':'保有ペア送信',
            '2枚のクリック送信完了':'ペア送信','取得失敗':'取得失敗',
            'ペアのクリック送信失敗':'送信失敗','予約確定':'予約確定',
            'クリック中止':'送信中止','2枚目を中止':'2枚目中止',
            '保有ペアの消去を全体認識で確認':'保有ペア消去確認',
        }
        if not isinstance(label,str) or label not in captions:
            return False
        ids = detail.get('pair') or ()
        if not ids and detail.get('index') is not None:
            ids = [detail['index']]
        suffix = ' '.join(f'#{n}' for n in ids)
        self.history.insert(0,(time.strftime('%H:%M:%S'),captions[label],suffix))
        del self.history[4:]
        return True

    def draw_history(self,p,w,h,design='classic'):
        a,b = self.accent,self.secondary
        title = {'classic':'EVENT LOG','table':'牌 譜','pulse':'// ACTIVITY','radio':'JOURNAL'}[design]
        text(p,12,19,title,13,a)
        text(p,169,18,'LATEST',10,b)
        stroke(p,a)
        p.drawLine(12,25,209,25)
        if not self.history:
            text(p,111,76,'操作待ち',14,a,True)
        for i,(stamp,caption,suffix) in enumerate(self.history):
            y = 43+22*i
            color = a if i==0 else GHOST
            if design=='table':
                tile(p,10,y-14,19,20,a)
                text(p,19,y,str(i+1),11,a,True)
                text(p,35,y,stamp[3:],11,b)
            elif design=='pulse':
                p.fillRect(10,y-10,3,11,QColor(b if i==0 else a))
                text(p,18,y,stamp,11,color)
            elif design=='radio':
                text(p,10,y,stamp,11,b)
                if i<3:
                    stroke(p,'#55888888')
                    p.drawLine(10,y+5,209,y+5)
            else:
                text(p,10,y,stamp,11,b)
            text(p,73,y,caption,12,color)
            if suffix:
                text(p,182,y,suffix,11,color,True)

    def draw_suits(self,p,w,h):
        for i,(suit,n) in enumerate(zip('萬筒索字',self.suits)):
            x = 10+47*i
            stroke(p,self.accent,1.3)
            p.setBrush(QColor('#38101924'))
            p.drawRoundedRect(QRectF(x,9,42,68),5,5)
            font = QFont('Yu Gothic UI')
            font.setPixelSize(22)
            font.setBold(True)
            p.setFont(font)
            p.setPen(QColor(self.secondary if i==0 else self.accent))
            p.drawText(QRectF(x,12,42,32),Qt.AlignmentFlag.AlignCenter,suit)
            text(p,x+21,66,f'{n:02}',18,self.accent,True)


    def draw_stats(self,p,key,design,w,h):
        st = self.stats
        a,b = self.accent,self.secondary
        now = time.monotonic()
        table = design=='table'
        retro = design=='radio'
        tech = design=='pulse'
        if key=='eta':
            speed = st.speed(now)
            seconds = st.duration if st.duration is not None else (
                st.remaining/speed if speed and st.remaining else None)
            clock = '--:--' if seconds is None else f'{int(seconds)//60:02}:{int(seconds)%60:02}'
            caption = '消失時の経過' if st.duration is not None else '残り目安'
            count = '--' if st.remaining is None else str(st.remaining)
            rate = f'{speed:.2f}/s' if speed else '--/s'
            if table:
                tile(p,10,9,56,72,a)
                text(p,38,42,count,23,a,True)
                text(p,38,64,'組',12,b,True)
                text(p,128,24,caption,12,b,True)
                text(p,128,53,clock,26,a,True)
                text(p,128,73,rate,12,a,True)
            else:
                text(p,13,18,caption,11,b)
                text(p,147,18,count+' 組',12,a,True)
                if retro:
                    for x in (27,101):
                        stroke(p,a)
                        p.drawRoundedRect(QRectF(x,23,66,45),6,6)
                if retro:
                    text(p,60,58,clock.split(':')[0],35,a,True)
                    text(p,134,58,clock.split(':')[1],35,a,True)
                else:
                    text(p,97,58,clock,35,a,True)
                text(p,97,81,rate,12,b,True)
                if tech:
                    for x in (17,149):
                        for i in range(5):
                            p.fillRect(x+6*i,72,3,9,QColor(a))
        elif key=='heat':
            text(p,12,17,'取得位置' if table else 'HEAT MAP',11,a)
            text(p,139,17,str(sum(st.grid)),12,b,True)
            peak = max(1,max(st.grid))
            for i,n in enumerate(st.grid):
                x,y = 17+13*(i%12),30+13*(i//12)
                color = QColor.fromHsv(round(222*(1-n/peak)),210,255,218) if n else QColor(a)
                if not n:
                    color.setAlpha(42)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(color)
                if retro:
                    p.drawEllipse(QPointF(x,y),5 if n else 2,5 if n else 2)
                else:
                    p.drawRoundedRect(QRectF(x-5,y-5,11,11),3 if table else 0,3 if table else 0)
            if st.last:
                i,stamp = st.last
                stroke(p,'#ffffff',1.5)
                r = 6+min(1,(now-stamp)*2)*6 if now-stamp<.5 else 6
                p.drawEllipse(QPointF(17+13*(i%12),30+13*(i//12)),r,r)
        else:
            value = f'{st.cpu[-1]:.1%}' if st.cpu else '--%'
            ram = f'{st.ram:.0f} MB' if st.ram is not None else '-- MB'
            ms = f'{self.values[-1]:.0f} ms' if self.values else '-- ms'
            scan = f'{st.scan:.0%}' if st.scan is not None else '--%'
            label = 'PC' if st.system else 'APP'
            if table:
                for i,(name,v) in enumerate(((label,value),('認識',scan),('RAM',ram))):
                    x=9+69*i
                    tile(p,x,9,64,65,a)
                    text(p,x+32,29,name,12,b,True)
                    text(p,x+32,54,v,13,a,True)
                text(p,111,96,ms,14,a,True)
            else:
                text(p,13,23,label+' '+value,17,a)
                text(p,168,22,ram,12,b,True)
                stroke(p,'#556e8b99')
                for y in (36,56,76):
                    p.drawLine(14,y,207,y)
                pts=[]
                for i,v in enumerate(reversed(st.cpu)):
                    x = 205-6.5*i
                    if tech or retro:
                        p.fillRect(QRectF(x-4,75-v*40,5,1+v*40),QColor(a))
                    if not tech:
                        pts.append(QPointF(x,75-v*40))
                if pts:
                    stroke(p,a,2)
                    p.drawPolyline(QPolygonF(pts))
                    p.drawEllipse(pts[0],2,2)
                text(p,14,96,'SCAN '+scan,12,b)
                text(p,169,96,ms,12,a,True)

    def draw_variant(self,p,key,design,w,h,right=False):
        a,b = self.accent,self.secondary
        if design in hud_styles.STYLES:
            hud_styles.panel(p,design,w,h,a,b,right)
            if key=='spectrum':
                hud_styles.bars(p,design,self.sound[1],w,h,a,b)
                return
            if design in ('minimal','glass','fever') and key not in ('eta','heat','cpu'):
                getattr(self,'draw_'+key)(p,w,h)
                return
            design = {'rush':'pulse','fever':'pulse','iso':'pulse','bold':'pulse',
                      'steam':'radio','cute':'table','cat':'table'}.get(design,'classic')
        elif design=='pulse':
            cut_panel(p,w,h,a,right)
        else:
            p.drawRoundedRect(QRectF(1,1,w-2,h-2),13,13)
        table,tech = design=='table',design=='pulse'
        if key in ('eta','heat','cpu'):
            self.draw_stats(p,key,design,w,h)
        elif key=='line':
            last = f'{self.values[-1]:.0f}' if self.values else '--'
            text(p,12,24,last+' ms',20,a)
            text(p,184,21,f'{self.known}/{self.total}',13,b,True)
            for values,peak,color,direction in ((self.values,max((100,*self.values)),a,1),(self.rates,1,b,-1)):
                points=[]
                for i,value in enumerate(reversed(values)):
                    x = 216-i*22
                    v = min(1,value/peak)
                    if table:
                        stick(p,x+direction*4,96,5+56*v,color)
                    elif tech:
                        p.fillRect(QRectF(x-7,65-(30*v if direction==1 else 0),14,1+30*v),QColor(color))
                    else:
                        points.append(QPointF(x,94-59*v))
                if points:
                    stroke(p,color,2)
                    p.drawPolyline(QPolygonF(points))
                    for point in points:
                        p.drawEllipse(point,3,3)
            if not table:
                stroke(p,'#66eeeeee')
                for y in ([65] if tech else range(35,96,12)):
                    p.drawLine(9,y,227,y)
        elif key=='radar':
            for i,(label,value) in enumerate(zip(('ID','FREE','PAIR','SLOT','SCORE'),self.axes)):
                hue = b if i%2 else a
                if table:
                    x,y = (9+i*53,10) if i<3 else (36+(i-3)*53,88)
                    tile(p,x,y,48,71,hue)
                    text(p,x+24,y+23,label,11,hue,True)
                    text(p,x+24,y+51,f'{value:.0%}',15,hue,True)
                elif tech:
                    r=75-11*i
                    box=QRectF(87-r,86-r,2*r,2*r)
                    stroke(p,'#407b9bbb',6)
                    p.drawArc(box,0,-270*16)
                    stroke(p,hue,6)
                    p.drawArc(box,0,round(-270*16*value))
                    text(p,90,15+i*12,f'{label:5} {value:.0%}',10,hue)
                else:
                    y=22+i*32
                    text(p,9,y,label,12,a)
                    text(p,145,y,f'{value:.0%}',12,b,True)
                    for j in range(12):
                        p.fillRect(51+j*6,y-11,4,13,QColor(a if j<round(value*12) else '#554d413c'))
        elif key=='wave':
            wave,bands,volume=self.sound
            if table or tech:
                def point(i,r):
                    return QPointF(79+r*sin(i*pi/60),79-r*cos(i*pi/60))
                if table:
                    for i,v in enumerate(bands):
                        stroke(p,b if i%3==0 else a,2)
                        p.drawEllipse(point(i*5,39+26*v),2+5*v,2+5*v)
                    for i in range(8):
                        stroke(p,b)
                        p.drawEllipse(point(i*15,27),4,4)
                else:
                    for hue,d in ((a,1),(b,-1)):
                        stroke(p,hue,2)
                        p.drawPolygon(QPolygonF([point(i,50+d*(3+21*v)) for i,v in enumerate(wave)]))
                text(p,79,84,'N/A' if self.audio.error else f'{volume:.0%}',14,a,True)
            else:
                text(p,79,24,'STEREO',14,b,True)
                for d,hue in ((1,a),(-1,b)):
                    stroke(p,hue,2)
                    p.drawPolyline(QPolygonF([QPointF(10+i*138/119,79+d*(2+44*v)) for i,v in enumerate(wave)]))
                text(p,79,143,'N/A' if self.audio.error else f'{volume:.0%}',15,a,True)
        elif key=='spectrum':
            points=[]
            for i,v in enumerate(self.sound[1]):
                x=14+i*8
                if table:
                    stick(p,x,77,5+60*v,b if i%4==0 else a)
                elif tech:
                    for d,hue in ((1,a),(-1,b)):
                        stroke(p,hue,4)
                        p.drawLine(QPointF(x,44),QPointF(x,44+d*(2+34*v)))
                else:
                    points.append(QPointF(x,68-56*v))
            if points:
                stroke(p,b)
                for x in range(14,199,8):
                    p.drawLine(x,72,x,80 if x%32==14 else 76)
                stroke(p,a,2)
                p.drawPolyline(QPolygonF(points))
        elif key=='history':
            self.draw_history(p,w,h,design)
        else:
            total=sum(self.suits)
            for i,(name,n) in enumerate(zip('萬筒索字',self.suits)):
                hue=a if i%2==0 else b
                if table:
                    x,y=((102,17),(161,48),(102,77),(43,48))[i]
                    text(p,x,y,f'{name} {n}',15,hue,True)
                    if not i:
                        tile(p,81,25,42,35,b)
                        text(p,102,48,str(total),15,a,True)
                else:
                    y=18+18*i
                    text(p,14,y,name,13,hue)
                    if tech:
                        p.fillRect(36,y-10,round(120*n/max(1,*self.suits)),9,QColor(hue))
                    else:
                        text(p,37,y,'.'*13,12,hue)
                        text(p,142,y,f'{n/max(1,total):.0%}',12,b,True)
                    text(p,181,y,str(n),14,hue,True)


def tile(p,x,y,w,h,color):
    stroke(p,color,1.4)
    p.setBrush(QColor('#b5101924'))
    p.drawRoundedRect(QRectF(x,y,w,h),5,5)
    p.drawLine(x+4,y+h-4,x+w-4,y+h-4)


def stick(p,x,y,length,color):
    stroke(p,color,4)
    p.drawLine(QPointF(x,y),QPointF(x,y-length))
    stroke(p,'#243b37',1)
    for t in (.33,.66):
        p.drawLine(QPointF(x-2,y-length*t),QPointF(x+2,y-length*t))


def cut_panel(p,w,h,color,right=False):
    p.setPen(QPen(QColor(color),1.3))
    points = [(1,1),(w-14,1),(w-1,14),(w-1,h-14),(w-14,h-1),(1,h-1)]
    p.drawPolygon(QPolygonF([QPointF(w-x if right else x,y) for x,y in points]))


def draw_control(p,on,color,design,right):
    hue=color
    stroke(p,hue)
    p.setBrush(QColor('#ca101924'))
    if design=='table':
        p.drawRoundedRect(QRectF(2,4,142,30),6,6)
        for i,name in enumerate('自動'):
            tile(p,8+i*28,1,25,35,hue)
            text(p,20+i*28,23,name,16,hue,True)
        text(p,101,25,'運転中' if on else '停止中',15,hue,True)
    elif design=='pulse':
        cut_panel(p,146,38,hue,right)
        if on:
            for x in (16,24):
                p.fillRect(x,10,5,18,QColor(hue))
        else:
            p.setBrush(QColor(hue))
            p.drawPolygon(QPolygonF([QPointF(17,10),QPointF(31,19),QPointF(17,28)]))
        text(p,40,24,'AUTO '+('ON' if on else 'OFF'),14,hue)
        for i in range(3):
            stroke(p,hue,2)
            p.drawLine(114+i*7,26,120+i*7,12)
    else:
        p.drawRoundedRect(QRectF(1,1,144,36),18,18)
        p.setBrush(QColor(hue if on else '#493832'))
        p.drawEllipse(QPointF(21,19),10,10)
        text(p,83,24,'AUTO / '+('ON' if on else 'OFF'),15,hue,True)
