"""Application chrome. Board hints and user HUD colors have their own palettes."""
import os
import ctypes
from PySide6.QtCore import Qt, QObject, QEvent, QRectF, QSize
from PySide6.QtGui import QColor, QPalette, QIcon, QPixmap, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QProxyStyle, QStyle, QDialog, QMainWindow,
                               QTableWidget, QListWidget, QPushButton, QSpinBox, QDoubleSpinBox, QLineEdit)
from PySide6.QtSvg import QSvgRenderer

MODES = (('auto','自動（Windows に合わせる）'), ('dark','Dark'), ('white','White'))
DARK = ('#101716','#192421','#24332f','#42d6a4','#ecf4f1','#9cb6ab','#e5bd73','#354c44','#183e32')
LIGHT = ('#f5f7f6','#ffffff','#f0f3f2','#087f5b','#202b27','#566c63','#895e14','#cbd9d2','#ddf3e9')


class Controls(QProxyStyle):
    def pixelMetric(self,metric,option=None,widget=None):
        if metric==QStyle.PM_IndicatorWidth:
            return 34
        if metric==QStyle.PM_IndicatorHeight:
            return 20
        return super().pixelMetric(metric,option,widget)

    def drawPrimitive(self,element,opt,painter,widget=None):
        if element!=QStyle.PE_IndicatorCheckBox:
            return super().drawPrimitive(element,opt,painter,widget)
        on = bool(opt.state & QStyle.State_On)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        if not opt.state & QStyle.State_Enabled:
            painter.setOpacity(.55)
        palette = QApplication.palette()
        track = palette.highlight().color() if on else palette.placeholderText().color()
        if opt.state & QStyle.State_MouseOver:
            track = track.lighter(112)
        painter.setPen(Qt.NoPen)
        painter.setBrush(track)
        box=QRectF(opt.rect).adjusted(0,1,0,-1)
        painter.drawRoundedRect(box,9,9)
        painter.setBrush(palette.highlightedText() if on else palette.base())
        painter.drawEllipse(QRectF(box.right()-16 if on else box.left()+2,box.top()+2,14,14))
        painter.restore()


PATHS = {
    '編集':'M4 15L16 3l5 5-12 12-6 1z M13 6l5 5 M4 15l5 5',
    '一覧更新':'M20 10a8 8 0 1 0 -1 7 M20 4v6h-6',
    '次のペア':'M4 5l10 7-10 7z M19 5v14',
    '開始':'M6 4l13 8-13 8z',
    '一時停止':'M6 4h4v16H6z M14 4h4v16h-4z',
    '表':'M3 4h18v16H3z M3 9h18 M3 14h18 M9 9v11 M15 9v11',
    '設定':'M10 3h4l1 3 3-1 3 4-2 3 2 3-3 4-3-1-1 3h-4l-1-3-3 1-3-4 2-3-2-3 3-4 3 1z M15 12a3 3 0 1 1 -6 0a3 3 0 1 1 6 0',
    'ペア・オート':'M13 2L4 14h7l-1 8 10-13h-8z',
    '先読み':'M4 19L19 4 M7 4h12v12 M5 7v12h12',
    '案内表示':'M2 4h20v13H2z M12 17v4 M8 21h8',
    'お遊び':'M3 19V9 M9 19V4 M15 19v-7 M21 19V6',
    '認識・盤面':'M3 9V3h6 M15 3h6v6 M21 15v6h-6 M9 21H3v-6 M8 8h8v8H8z',
    '認識補助':'M3 6h18 M3 12h18 M3 18h18 M8 4v4 M16 10v4 M10 16v4',
    '認識時間の表示':'M20 14a8 8 0 1 1-16 0a8 8 0 1 1 16 0 M12 14l3-4 M9 2h6 M12 2v4',
    '個人プリセット':'M16 7a4 4 0 1 1-8 0a4 4 0 1 1 8 0 M4 21a8 7 0 0 1 16 0',
    'ゲーム別設定':'M2 8l10-5 10 5-10 5z M2 12l10 5 10-5 M2 16l10 5 10-5',
    '履歴・統計':'M3 4v17h18 M6 16l5-6 4 3 6-8',
}
PATHS['一般・デバッグ']=PATHS['設定']


def icon(name,color):
    path=PATHS.get(name)
    if not path:
        return QIcon()
    fill=color if name in ('開始','一時停止') else 'none'
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{path}" stroke="{color}" fill="{fill}" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/></svg>'
    pix=QPixmap(48,48)
    pix.fill(Qt.transparent)
    painter=QPainter(pix)
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    return QIcon(pix)


def stylesheet(colors):
    bg,panel,field,accent,fg,muted,gold,border,selected=colors
    return f"""
    QMainWindow, QDialog, QMessageBox {{ background:{bg}; }}
    QToolTip {{ background:{panel};color:{fg};border:1px solid {border}; padding:5px; }}
    QMenu {{ background:{panel}; color:{fg};padding:4px;border:1px solid {border}; }}
    QMenu::item {{ padding:6px 24px; }}
    QMenu::item:selected {{ background:{selected}; color:{accent}; }}
    QMenu::item:disabled {{ color:{muted}; }}
    QLineEdit, QComboBox, QPlainTextEdit, QTextEdit {{
        background:{field}; color:{fg}; border:1px solid {border}; border-radius:5px; padding:4px 6px;
    }}
    QSpinBox,QDoubleSpinBox {{background:{field}; color:{fg};min-height:26px;}}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{border-color:{accent};}}
    QPushButton {{ background:{panel};color:{fg};border:1px solid {border};padding:5px 9px;border-radius:6px; }}
    QPushButton:hover, QPushButton:checked {{ color:{accent};background:{selected};border-color:{accent}; }}
    QPushButton:focus {{ border-color:{accent}; }}
    QPushButton:pressed {{ background:{border}; }}
    QPushButton[role="primary"] {{background:{accent};color:{bg};border-color:{accent};font-weight:600;}}
    QPushButton[role="primary"]:hover {{background:{QColor(accent).lighter(112).name()};}}
    QPushButton[role="reset"] {{color:{gold};}}
    QPushButton[tool="true"] {{padding:0;}}
    QPushButton[role="help"] {{color:{accent};border-radius:12px;padding:0;background:{selected};}}
    QPushButton:disabled,QLineEdit:disabled,QSpinBox:disabled,QDoubleSpinBox:disabled,QComboBox:disabled {{
        color:{muted}; background:{bg}; border-color:{border};
    }}
    QCheckBox {{spacing:7px;}}
    QFrame#appearanceCard {{background:{panel};border:1px solid {border};border-radius:8px;}}
    QTabBar#funTabs::tab {{padding:7px 8px;background:{panel};color:{muted};border-bottom:2px solid {border};}}
    QTabBar#funTabs::tab:hover {{background:{field};color:{fg};}}
    QTabBar#funTabs::tab:selected {{background:{selected};color:{accent};border-bottom:2px solid {accent};}}
    QAbstractSpinBox[locked="true"],QAbstractSpinBox[locked="true"] QLineEdit {{
        background:{"#303030" if colors==DARK else "#e8e8e8"};color:{"#c8c8c8" if colors==DARK else "#555555"};
    }}
    QTabWidget#settingsPages::pane {{border:0;}}
    QScrollArea {{border:0;}}
    QTableWidget,QListWidget,QTreeView {{background:{panel};alternate-background-color:{field};border:1px solid {border};border-radius:6px;gridline-color:{border};}}
    QHeaderView::section {{background:{field};color:{fg};border:none;padding:6px;font-weight:600;}}
    QListWidget#settingsNav::item {{padding:6px 4px;border-left:3px solid transparent;}}
    QListWidget#settingsNav::item:hover {{background:{field};}}
    QListWidget#settingsNav::item:selected {{background:{selected};color:{accent};border-left:3px solid {accent};}}
    QLabel[role="section"] {{font-weight:600;color:{accent};padding:6px 8px;background:{selected};border-left:3px solid {accent};}}
    QLabel[role="banner"] {{background:{panel};color:{fg};padding:7px 10px;border:1px solid {border};border-left:3px solid {accent};border-radius:5px;}}
    QLabel[role="muted"] {{color:{muted};}}
    QScrollBar:vertical {{background:{bg};width:11px;margin:0;}}
    QScrollBar::handle:vertical {{background:{border};min-height:30px;border-radius:4px;}}
    QScrollBar::handle:vertical:hover {{background:{muted};}}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{height:0;}}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{background:transparent;}}
    """


class Appearance(QObject):
    def __init__(self,app):
        super().__init__(app)
        self.app=app
        self.mode=None
        self.dark=None
        app.setStyle(Controls('Fusion'))
        app.styleHints().colorSchemeChanged.connect(self.scheme_changed)
        app.installEventFilter(self)

    def scheme_changed(self,scheme):
        if self.mode=='auto':
            self.apply('auto',scheme)

    def title(self,widget):
        if self.app.platformName()=='windows' and os.name=='nt':
            flag=ctypes.c_int(int(self.dark))
            ctypes.windll.dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(int(widget.winId())),20,
                                                       ctypes.byref(flag),ctypes.sizeof(flag))

    def eventFilter(self,obj,event):
        if event.type()==QEvent.Show:
            if isinstance(obj,(QMainWindow,QDialog)) or obj.objectName()=='miniBoard':
                self.title(obj)
            elif isinstance(obj,QTableWidget):
                obj.setAlternatingRowColors(True)
        return False

    def apply(self,mode,scheme=None):
        self.mode=mode
        dark = mode=='dark' or (mode=='auto' and (scheme or self.app.styleHints().colorScheme())==Qt.ColorScheme.Dark)
        if dark==self.dark:
            return
        self.dark=dark
        colors=DARK if dark else LIGHT
        bg,panel,field,accent,fg,muted,gold,border,selected=colors
        pal=QPalette()
        for role,value in {'Window':bg,'Base':panel,'AlternateBase':field,'Button':panel,'Text':fg,
                           'WindowText':fg,'ButtonText':fg,'PlaceholderText':muted,'Link':accent,
                           'Highlight':accent,'HighlightedText':bg,'ToolTipBase':panel,'ToolTipText':fg,
                           'Mid':border,'BrightText':gold,'Light':field,'Dark':border}.items():
            pal.setColor(getattr(QPalette.ColorRole,role),QColor(value))
        for role in (QPalette.Text,QPalette.WindowText,QPalette.ButtonText):
            pal.setColor(QPalette.Disabled,role,QColor(muted))
        self.app.setPalette(pal)
        self.app.setStyleSheet(stylesheet(colors))
        for window in self.app.topLevelWidgets():
            if isinstance(window,(QDialog,QMainWindow)) or window.objectName()=='miniBoard':
                if window.isVisible():
                    self.title(window)
                for button in window.findChildren(QPushButton):
                    if button.property('tool'):
                        self.tool_icon(button)
                for nav in window.findChildren(QListWidget,'settingsNav'):
                    self.navigation(nav)

    def tool_icon(self,button):
        button.setIcon(icon(button.accessibleName(),(DARK if self.dark else LIGHT)[0 if button.property('role')=='primary' else 4]))
        button.setIconSize(QSize(19,19))

    def navigation(self,nav):
        for i in range(nav.count()):
            item=nav.item(i)
            item.setIcon(icon(item.text(),(DARK if self.dark else LIGHT)[3]))


def install(mode):
    app=QApplication.instance()
    if not hasattr(app,'helper_appearance'):
        app.helper_appearance=Appearance(app)
    app.helper_appearance.apply(mode)
    return app.helper_appearance


class LockedNumber:
    # Right-click anywhere in the editor, or use the pencil. Wheel is never input.
    def __init__(self):
        super().__init__()
        self.pencil = self.lineEdit().addAction(icon('編集','#808080'),QLineEdit.TrailingPosition)
        self.pencil.setToolTip('編集する（右クリックでも可）')
        self.pencil.triggered.connect(self.unlock)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self.unlock)
        self.lineEdit().setContextMenuPolicy(Qt.CustomContextMenu)
        self.lineEdit().customContextMenuRequested.connect(self.unlock)
        self.setFocusPolicy(Qt.StrongFocus)
        self.editingFinished.connect(self.lock)
        self.lock()

    def set_locked(self,locked):
        self.setReadOnly(locked)
        self.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons if locked else QSpinBox.ButtonSymbols.UpDownArrows)
        self.setProperty('locked',locked)
        self.pencil.setVisible(locked)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def lock(self):
        if not self.isReadOnly():
            self.set_locked(True)

    def unlock(self,*args):
        if self.isEnabled() and self.isReadOnly():
            self.set_locked(False)
            self.setFocus(Qt.OtherFocusReason)
            self.selectAll()

    def wheelEvent(self,event):
        event.ignore()

    def keyPressEvent(self,event):
        if self.isReadOnly() and event.key()==Qt.Key_F2:
            self.unlock()
            return
        super().keyPressEvent(event)


class Number(LockedNumber,QSpinBox):
    pass


class Decimal(LockedNumber,QDoubleSpinBox):
    pass
