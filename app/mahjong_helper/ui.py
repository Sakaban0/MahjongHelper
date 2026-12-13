from __future__ import annotations

from pathlib import Path
from threading import Event
from . import continuation, planner, timeline, review, autoplay, success
from .session import Session, batch_interval
from .auto_timing import AutoMeter, StockTiming, ChainTiming
from math import ceil
from .sounds import Sounds, Combo, TONES
from PySide6.QtWidgets import QToolTip
import copy
from collections import deque
import json
import os
import time
import uuid

import cv2
from PySide6.QtCore import QEvent, Qt, QRectF, Signal, QObject, QRunnable, QThreadPool, QTimer
from PySide6.QtGui import QCursor, QRegion, QColor, QImage, QPainter, QPen, QPixmap, QShortcut, QKeySequence, QFontDatabase, QFontMetrics, QFont
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QScrollBar, QMenu, QFileDialog, QMessageBox, QTableWidget, QTableWidgetItem,
    QListWidget, QListWidgetItem, QAbstractItemView, QSplitter, QScrollArea, QTabWidget, QComboBox, QCheckBox, QDialog,
    QPlainTextEdit, QDialogButtonBox, QFormLayout, QDoubleSpinBox, QSpinBox, QLineEdit, QInputDialog)

from . import appearance, hud, stall, __version__, settling, projection, observations
from .attempts import Attempts, save_attempt
from .core import (Settings, Recognizer, RecognitionCache, Tile, Result, effective_pair_ranks, StabilityGate, read_image,
                   write_image, infer_size, evaluate, project, pair_status, selection_highlight, same_face_detail)
from .capture import AdaptiveCapture, PrintWindowCapture, list_windows, active, client_geometry, roi_pixels


def pixmap(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return QPixmap.fromImage(QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy())


ZONE_TYPES = (('ignored_regions', '無視領域'), ('stock_regions', '保有マス'))


def zone_entries(settings):
    return [(key, index, rect) for key, _ in ZONE_TYPES
            for index, rect in enumerate(getattr(settings, key))]


def paint_zones(painter, entries, width, height, selected=-1):
    painter.save()
    for number, (_, _, (x, y, w, h)) in enumerate(entries):
        rect = QRectF(x*width, y*height, w*width, h*height)
        pen = QPen(QColor('black'), 4 if number == selected else 2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawRect(rect)
        if number == selected:
            pen.setColor(QColor('white'))
            pen.setWidth(1)
            pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRect(rect)
    painter.restore()


def displayed_slots(result, selected, count):
    pinned = getattr(result, 'pinned_slots', None)
    if pinned is not None:
        return pinned
    start = selected % len(result.pairs) if result.pairs else 0
    return {i: pair for i, pair in enumerate(result.pairs[start:start+count])}


def reconcile_slots(previous, result):
    old = {t.index: t for t in previous.tiles}
    lookup = {frozenset(pair): pair for pair in result.pairs}
    matches = {}
    for slot, pair in previous.pinned_slots.items():
        ids = []
        for index in pair:
            tile = old[index]
            x, y, w, h = tile.rect
            candidates = [t.index for t in result.tiles if t.pattern == tile.pattern
                          and abs(t.rect[0]+t.rect[2]/2-x-w/2)<.2*w
                          and abs(t.rect[1]+t.rect[3]/2-y-h/2)<.2*h]
            if len(candidates) == 1:
                ids.append(candidates[0])
        recognized = lookup.get(frozenset(ids))
        if recognized is not None:
            matches[slot] = recognized
    return matches


PAIR_COLORS = ('#00e5ff', '#ff78c8', '#ffc04d', '#a991ff', '#64e6ab')


def route_for(result, slots):
    if not slots or not getattr(result,'dashed_route',False):
        return ()
    first = tuple(next(iter(slots.values())))
    return result.preview_paths.get(first,result.routes.get(first,()))[:result.hint_style[4]+1]


def guide_text(result):
    advice = getattr(result,'advice',None)
    if advice:
        lookup = {t.index:t.pattern for t in result.tiles}
        order = ' → '.join(f'#{i} {lookup[i]}' for i in advice['move'])
        pair = '・'.join(f'#{i}' for i in advice['pair'])
        if advice.get('next_pair'):
            pair += ' → ' + '・'.join(f'#{i}' for i in advice['next_pair'])
        mode = '0キーで自動' if getattr(result,'auto_stock_ready',False) else '手動'
        return (f"保有候補（{mode}） {order}　移動後の予測 {pair}　"
                f"解放 {advice['unlocked']}枚　空き見込み {advice['slots_left']}枠")
    text = 'ペア線：' + pair_status(result)
    if result.pairs and getattr(result,'next_choices',{}):
        options = result.next_choices.get(tuple(result.pairs[0]))
        if options is not None:
            text += f'　先頭ペア取得後の候補 {options}組（予測）'
    if getattr(result,'danger_pairs',None) and result.hint_style[3]:
        text += '　！ 1〜2組の取得後に次の手が見えない候補あり（予測）'
    return text


def paint_strategy(painter,result,slots,lookup):
    if not hasattr(result,'hint_style'):
        return
    opacity,speed,numbers,warnings,_ = result.hint_style
    painter.save()

    def badge(rect,text,color):
        font = painter.font()
        font.setPixelSize(15)
        font.setBold(True)
        painter.setFont(font)
        size = painter.fontMetrics().horizontalAdvance(text)+10
        box = QRectF(rect.center().x()-size/2,rect.bottom()-24,size,22)
        painter.fillRect(box,QColor('#152438'))
        painter.setPen(QColor(color))
        painter.drawText(box,Qt.AlignmentFlag.AlignCenter,text)

    route = route_for(result,slots)
    for step,pair in enumerate(route[1:],1):
        color = ('#df84ff','#65dcff','#ffffff')[step-1]
        a,b = [QRectF(*lookup[i].rect) for i in pair]
        # Do not obscure a playable solid line with another line.
        if not any(set(pair)==set(p) for p in slots.values()):
            painter.setOpacity(opacity)
            pen = QPen(QColor(color),3)
            pen.setDashPattern([4,3])
            pen.setDashOffset(-(time.monotonic()*speed/3 % 7) if speed else 0)
            painter.setPen(pen)
            for rect in (a,b):
                painter.drawRect(rect.adjusted(4,4,-4,-4))
            painter.drawLine(a.center(),b.center())
            painter.setOpacity(1.)
        if numbers:
            for rect in (a,b):
                badge(rect,f'+{step}',color)
    if warnings:
        for pair in slots.values():
            if tuple(pair) in result.danger_pairs:
                a,b = [QRectF(*lookup[i].rect) for i in pair]
                center = (a.center()+b.center())/2
                badge(QRectF(center.x()-12,center.y()-11,24,24),'！','#ff9a74')
    if result.advice:
        for n,i in enumerate(result.advice['move'],1):
            rect = QRectF(*lookup[i].rect)
            painter.setPen(QPen(QColor('#ffab38'),4))
            painter.drawRect(rect.adjusted(3,3,-3,-3))
            badge(rect,f'保有{n}','#ffbc54')
    painter.restore()


def paint_hints(painter, result, selected, all_tiles, labels=False, pair_count=1, green_free=False):
    if not result:
        return
    slots = displayed_slots(result, selected, pair_count)
    colors = PAIR_COLORS
    palette = getattr(result, 'preview_colors', {})
    chosen = {}
    for offset, pair in slots.items():
        for index in pair:
            chosen.setdefault(index, colors[palette.get(pair, offset) % len(colors)])
    for tile in result.tiles:
        held = tile.visual.get("stock", False)
        if not held and not labels and tile.index not in chosen and not (all_tiles and tile.state == '取れる'):
            continue
        color = chosen[tile.index] if tile.index in chosen else {'取れる':'#58e68b', '取れない':'#f97373'}.get(tile.state, '#ffd166')
        painter.setPen(QPen(QColor("#58e68b" if held or (green_free and tile.state == '取れる') else color), 2.5))
        painter.drawRect(QRectF(*tile.rect))
        if labels:
            x, y, _, _ = tile.rect
            label = f'#{tile.index}'
            if tile.auto_reason == '部分照合のため空き判定を保留':
                label += f' {tile.pattern}（部分）'
            painter.drawText(int(x), max(12, int(y)-3), label)
    lookup = {t.index: t for t in result.tiles}
    for offset, pair in slots.items():
        a, b = (lookup[i].rect for i in pair)
        painter.setPen(QPen(QColor(colors[palette.get(pair, offset) % len(colors)]), 3))
        painter.drawLine(int(a[0]+a[2]/2), int(a[1]+a[3]/2), int(b[0]+b[2]/2), int(b[1]+b[3]/2))
    paint_strategy(painter,result,slots,lookup)


class PriorityList(QListWidget):
    labels = {'safe':'次のペアが残る手を優先（予測）','clear':'認識済みの牌を全消しできるルート', 'chain':'連鎖取得できる数が多い', 'stock': '保有マスの牌', 'height': '段数の高い牌', 'near': '2枚が近いペア',
              'gain': '取得後に新しいペアが増える（予測）', 'open': '取得後に解放される牌が多い（予測）'}

    def __init__(self, ranks):
        super().__init__()
        self.setAccessibleName('ペアの優先順位')
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setAlternatingRowColors(True)
        self.load_ranks(ranks)
        self.setFixedHeight(sum(self.sizeHintForRow(i) for i in range(self.count())) + 2*self.frameWidth()+4)

    def load_ranks(self, ranks):
        self.clear()
        enabled = sorted((key for key in self.labels if ranks.get(key, 0)>0), key=ranks.get)
        disabled = [key for key in dict.fromkeys([*ranks, *self.labels])
                    if key in self.labels and key not in enabled]
        for key in [*enabled, 'off', *disabled]:
            item = QListWidgetItem(self.labels.get(key, '── ここから下は OFF ──'))
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsDropEnabled)
            if key == 'off':
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            self.addItem(item)
        self.setCurrentRow(0)

    def ranks(self):
        ranks = {}
        enabled = True
        for row in range(self.count()):
            key = self.item(row).data(Qt.ItemDataRole.UserRole)
            if key == 'off':
                enabled = False
            else:
                ranks[key] = row+1 if enabled else 0
        return ranks

    def move_current(self, delta):
        row = self.currentRow()
        if row >= 0 and 0 <= row+delta < self.count():
            self.insertItem(row+delta, self.takeItem(row))
            self.setCurrentRow(row+delta)


class SpeedDisplay:
    def __init__(self, settings):
        self.samples = deque(maxlen=10)
        self.configure(settings)

    def configure(self, settings):
        self.game = settings.speed_game
        self.mini = settings.speed_mini
        self.font = QFont(QApplication.font())
        self.font.setPixelSize(settings.speed_font_size)
        self.corner = settings.speed_corner
        self.position = settings.speed_position or [float('右' in self.corner), float('下' in self.corner)]

    def layout(self, width, height, mini=False):
        text = f'{self.samples[-1]:.0f} ms' if self.samples else '― ms'
        metrics = QFontMetrics(self.font)
        w = min(width, metrics.horizontalAdvance(text)+12)
        h = min(height, metrics.height()+4)
        x, y = (1, 0) if mini else self.position
        return QRectF((width-w)*x, (height-h)*y, w, h), text

    def paint(self, painter, width, height, mini=False):
        if not (self.mini if mini else self.game):
            return
        painter.save()
        painter.setFont(self.font)
        rect, text = self.layout(width, height, mini)
        painter.fillRect(rect, QColor(15, 25, 32, 224))
        ms = self.samples[-1] if self.samples else 0
        painter.setPen(QColor('#78f49c' if ms < 300 else '#ffda72' if ms < 700 else '#ff8989'))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()


class PairNotice:
    def __init__(self, settings):
        self.phase = 'idle'
        self.count = 0
        self.configure(settings)

    @property
    def text(self):
        if self.phase is None and self.count:
            return self.found_text.replace('{件数}', str(self.count))
        return self.messages[self.phase]

    def configure(self, settings):
        self.found_text = settings.found_pairs_text
        self.messages = {'idle': settings.idle_text, None: settings.no_pair_text, 'recognizing': settings.recognizing_text,
                         'searching': settings.searching_text}
        self.font = QFont(QApplication.font())
        self.font.setPixelSize(settings.notice_font_size)
        self.position = list(settings.no_pair_position)

    def layout(self, width, height, metrics):
        metrics = QFontMetrics(self.font)
        text = metrics.elidedText(self.text, Qt.TextElideMode.ElideRight, max(0, int(width)-18))
        w = min(width, metrics.horizontalAdvance(text)+18)
        h = min(height, metrics.height()+10)
        return QRectF((width-w)*self.position[0], (height-h)*self.position[1], w, h), text

    def paint(self, painter, width, height):
        painter.save()
        painter.setFont(self.font)
        rect, text = self.layout(width, height, painter.fontMetrics())
        painter.setPen(QPen(QColor('red'), 2))
        painter.setBrush(QColor('white'))
        painter.drawRect(rect.adjusted(1, 1, -1, -1))
        painter.setPen(QColor('black'))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()


class BoardScrollArea(QScrollArea):
    def wheelEvent(self, event):
        canvas = self.widget()
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if not (event.modifiers() & Qt.KeyboardModifier.ControlModifier and canvas.image is not None and delta):
            return super().wheelEvent(event)
        pos = event.position()
        bars = (self.horizontalScrollBar(), self.verticalScrollBar())
        anchor = [(bar.value()+point)/canvas.scale for bar,point in zip(bars,(pos.x(),pos.y()))]
        canvas.zoom = max(.25, min(5., canvas.zoom * 1.2**(max(-8, min(8, delta/120)))))
        canvas.set_image(canvas.image)
        for bar, coord, point in zip(bars, anchor, (pos.x(),pos.y())):
            bar.setValue(round(coord*canvas.scale-point))
        event.accept()


REVIEW_MARKS = {'取れる': '★', '取れない': '☆', '検出がおかしい': '×'}


def paint_review_marks(painter, result, marks, layers, missing, patterns):
    if result is None:
        return
    painter.save()
    for tile in [*result.tiles,*missing.values()]:
        if tile.index < 0:
            painter.setPen(QPen(QColor('#ff861c'),3,Qt.PenStyle.DashLine))
            painter.drawRect(QRectF(*tile.rect))
            painter.drawText(int(tile.rect[0]),max(13,int(tile.rect[1])-2),f'M{-tile.index}')
        label = REVIEW_MARKS.get(marks.get(tile.index), '')
        if tile.index in layers:
            label = f'{label} {layers[tile.index]}段'.strip()
        if tile.index in patterns:
            label = (label+' '+patterns[tile.index]).strip()
        if not label:
            continue
        x, y, w, h = tile.rect
        size = min(w, h, max(14, round(min(w, h) * .32)))
        painter.setPen(QColor('black'))
        font = painter.font()
        font.setPixelSize(max(1, int(size * .85)))
        painter.setFont(font)
        width = painter.fontMetrics().horizontalAdvance(label) + 4
        if width > w - 2:
            font.setPixelSize(max(1, int(font.pixelSize() * (w-2) / width)))
            painter.setFont(font)
            width = painter.fontMetrics().horizontalAdvance(label) + 4
        width = min(w-2, max(size, width))
        box = QRectF(x+w-width-1, y+1, width, size)
        painter.fillRect(box, QColor('white'))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, label)
    painter.restore()


REVIEW_KEYS = {Qt.Key.Key_Q:'取れる', Qt.Key.Key_W:'取れない', Qt.Key.Key_E:'検出がおかしい'}


class ReviewMenu(QMenu):
    def keyPressEvent(self, event):
        root = self.parentWidget() if isinstance(self.parentWidget(), ReviewMenu) else self
        mark = REVIEW_KEYS.get(event.key())
        if mark and not event.modifiers():
            root.key_mark = mark
            self.close()
            if root is not self:
                root.close()
            return
        if (Qt.Key.Key_1 <= event.key() <= Qt.Key.Key_9
                and not (event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier)
                and root.layers_enabled):
            root.digit_layer = event.key() - Qt.Key.Key_0
            self.close()
            if root is not self:
                root.close()
            return
        super().keyPressEvent(event)


class Canvas(QWidget):
    hud_menu = Signal(str,object)
    notice_moved = Signal()
    selected = Signal(tuple)
    zone_picked = Signal(int)
    tile_picked = Signal(int)
    tile_activated = Signal(int)

    def __init__(self):
        super().__init__()
        self.notice = None
        self.notice_offset = None
        self.guides = []
        self.hud_preview = None
        self.hud = None
        self.speed = self.drag_notice = None
        self.image = self.result = None
        self.pair_count = 1
        self.pair = 0
        self.all_tiles = False
        self.debug = True
        self.zoom = 1.
        self.scale = 1.
        self.zones = []
        self.selected_zone = -1
        self.region_drag = False
        self.drag_start = self.drag_end = None
        self.selected_tile = None
        self.review_enabled = False
        self.review_snapshot = None
        self.review_selection = set()
        self.review_stroke = set()
        self.review_anchor = self.review_last = None
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.review_marks = {}
        self.review_layers = {}
        self.missing = {}
        self.expected_patterns = {}
        self.moving_box = None
        self.next_missing = -1
        self.setMinimumSize(500, 300)

    def set_image(self, image):
        self.image = image
        if self.review_snapshot is not None:
            image = self.review_snapshot[0]
        self.scale = self.zoom * min(1., 1000/image.shape[1], 650/image.shape[0])
        self.setFixedSize(round(image.shape[1]*self.scale), round(image.shape[0]*self.scale))
        self.update()

    def paint_boundary(self,painter):
        painter.save()
        painter.resetTransform()
        painter.setBrush(Qt.NoBrush)
        for inset,color in ((0.5,'#152625'),(1.5,self.palette().highlight().color()),(2.5,'#ccffffff')):
            painter.setPen(QPen(QColor(color),1))
            painter.drawRect(QRectF(self.rect()).adjusted(inset,inset,-inset,-inset))
        painter.restore()

    def paintEvent(self, event):
        paint_start = time.perf_counter()
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().base())
        if self.review_snapshot is not None:
            image, result, pair, count = self.review_snapshot
            painter.scale(self.scale, self.scale)
            painter.drawPixmap(0, 0, pixmap(image))
            paint_hints(painter, result, pair, True, labels=True, pair_count=count)
            selected = self.review_selection | self.review_stroke
            if selected:
                painter.save()
                painter.setPen(QPen(QColor('#00efff'), 3))
                painter.setBrush(QColor(0, 190, 255, 58))
                for tile in [*result.tiles,*self.missing.values()]:
                    if tile.index in selected:
                        painter.drawRect(QRectF(*tile.rect).adjusted(4,4,-4,-4))
                painter.restore()
            paint_review_marks(painter, result, self.review_marks, self.review_layers, self.missing, self.expected_patterns)
            if self.hud_preview:
                self.hud_preview.draw(painter,image.shape[1],image.shape[0],True)
            self.paint_boundary(painter)
            return
        if self.image is None:
            painter.setPen(self.palette().text().color())
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, '対象ウィンドウを選択してください')
            if self.notice and self.notice.text and self.debug:
                self.notice.paint(painter, self.width(), self.height())
            if self.hud_preview:
                self.hud_preview.draw(painter,self.width(),self.height(),True)
            return
        painter.scale(self.scale, self.scale)
        painter.drawPixmap(0, 0, pixmap(self.image))
        paint_hints(painter, self.result, self.pair, self.all_tiles, self.debug, self.pair_count)
        if self.result and self.selected_tile is not None:
            tile = next((t for t in self.result.tiles if t.index == self.selected_tile), None)
            if tile:
                painter.setPen(QPen(QColor('#ff5cdd'), 3))
                painter.drawRect(QRectF(*tile.rect))
        if self.debug:
            paint_zones(painter, self.zones, self.image.shape[1], self.image.shape[0], self.selected_zone)
        if self.region_drag and self.drag_start and self.drag_end:
            painter.setPen(QPen(QColor('magenta'), 2))
            painter.drawRect(QRectF(self.drag_start[0], self.drag_start[1],
                                    self.drag_end[0]-self.drag_start[0], self.drag_end[1]-self.drag_start[1]).normalized())

        if self.notice and self.notice.text and self.debug and not self.region_drag:
            self.notice.paint(painter, self.image.shape[1], self.image.shape[0])
        if self.speed and not self.region_drag:
            self.speed.paint(painter, self.image.shape[1], self.image.shape[0])
        if self.hud and not self.region_drag:
            (self.hud_preview or self.hud).draw(painter,self.image.shape[1],self.image.shape[0],True)
        if self.notice_offset is not None:
            h,w = self.image.shape[:2]
            painter.setPen(QPen(QColor('#55ffde'),0,Qt.PenStyle.DashLine))
            for axis,t in self.guides:
                if axis==0:
                    painter.drawLine(t,0,t,h)
                else:
                    painter.drawLine(0,t,w,t)
            for part,rect in self.drag_parts():
                if part is self.drag_notice:
                    painter.drawRect(rect)
                    painter.resetTransform()
                    label = f'X {rect.x():.0f}   Y {rect.y():.0f} px'
                    width = painter.fontMetrics().horizontalAdvance(label)+12
                    x=max(0,min(self.width()-width,round(rect.x()*self.scale)))
                    y=round(rect.y()*self.scale)-26
                    if y<0:
                        y=min(self.height()-25,round(rect.bottom()*self.scale)+2)
                    painter.fillRect(x,y,width,24,QColor('#ee102535'))
                    painter.drawText(x+6,y+17,label)
                    break
        self.paint_boundary(painter)
        if hasattr(self.result, 'performance') and 'preview_ms' not in self.result.performance:
            self.result.performance['preview_ms'] = round((time.perf_counter()-paint_start)*1000, 2)

    def mousePressEvent(self, event):
        if (self.image is not None and self.review_snapshot is None and not self.region_drag
                and event.button()==Qt.MouseButton.LeftButton):
            x,y = event.position().x()/self.scale,event.position().y()/self.scale
            for part,rect in self.drag_parts():
                if rect.contains(x,y):
                    self.drag_notice = part
                    self.drag_origin = rect.x(),rect.y()
                    self.notice_offset = x-rect.x(),y-rect.y()
                    self.drag_start = self.drag_end = None
                    return
        if (self.can_review() and event.button() == Qt.MouseButton.LeftButton
                and event.modifiers() == Qt.KeyboardModifier.ShiftModifier):
            self.freeze_review()
            self.review_anchor = event.position()
            self.review_last = None
            self.update()
            return
        if self.can_review() and event.button()==Qt.MouseButton.LeftButton and self.missing:
            tile = self.review_at(event.position())
            if tile and tile.index<0:
                self.moving_box = (tile,event.position(),tile.rect)
                return
        if self.review_selection and event.button() == Qt.MouseButton.LeftButton:
            self.review_selection.clear()
            self.finish_review_edit()
            return
        if self.review_snapshot is not None:
            return
        if self.image is not None and event.button() == Qt.MouseButton.LeftButton:
            self.drag_start = (event.position().x()/self.scale, event.position().y()/self.scale)
            self.drag_end = self.drag_start

    def drag_parts(self):
        h,w = self.image.shape[:2]
        if self.hud:
            for part in reversed(self.hud.parts):
                yield part,part.layout(w,h)[0]
        if self.speed and self.speed.game:
            yield self.speed,self.speed.layout(w,h)[0]
        if self.notice and self.debug and self.notice.text:
            yield self.notice,self.notice.layout(w,h,self.fontMetrics())[0]

    def move_notice(self,pos,modifiers=Qt.KeyboardModifier.NoModifier):
        h,w = self.image.shape[:2]
        items = list(self.drag_parts())
        rect = next((r for part,r in items if part is self.drag_notice),None)
        if rect is None:
            return
        raw = [v/self.scale-offset for v,offset in zip((pos.x(),pos.y()),self.notice_offset)]
        self.guides.clear()
        free = modifiers & Qt.KeyboardModifier.AltModifier
        lock = None
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            lock = 1 if abs(raw[0]-self.drag_origin[0])>=abs(raw[1]-self.drag_origin[1]) else 0
        uv = []
        for axis,(limit,length) in enumerate(((w,rect.width()),(h,rect.height()))):
            span = max(0,limit-length)
            value = raw[axis] if free else round(raw[axis])
            if axis==lock:
                value = self.drag_origin[axis]
            elif modifiers & Qt.KeyboardModifier.ControlModifier and not free:
                candidates=[]
                for other,box in items:
                    if other is self.drag_notice:
                        continue
                    origin,size = (box.x(),box.width()) if axis==0 else (box.y(),box.height())
                    for edge,offset in ((0,0),(1,1),(.5,.5),(0,1),(1,0)):
                        target = origin+size*edge
                        aligned = round(target-length*offset)
                        if 0<=aligned<=span and abs(value-aligned)*self.scale<=7:
                            candidates.append((abs(value-aligned),aligned,target))
                if candidates:
                    _,value,target = min(candidates)
                    self.guides.append((axis,round(target)))
            uv.append(min(span,max(0,value))/max(1,span))
        self.drag_notice.position = uv
        self.update()

    def reset_stroke(self):
        self.review_anchor = self.review_last = None
        self.review_stroke.clear()

    def extend_stroke(self, pos):
        if self.review_last is None:
            delta = pos - self.review_anchor
            if max(abs(delta.x()), abs(delta.y())) < 5:
                return
            self.review_last = self.review_anchor
        # Test the entire segment between mouse events, including fast sweeps.
        def pixel(point):
            return int(point.x() // self.scale), int(point.y() // self.scale)
        start, end = pixel(self.review_last), pixel(pos)
        self.review_last = pos
        before = len(self.review_stroke)
        for tile in [*self.review_snapshot[1].tiles,*self.missing.values()]:
            if tile.index not in self.review_stroke and cv2.clipLine(
                    tuple(map(round,tile.rect)), start, end)[0]:
                self.review_stroke.add(tile.index)
        if len(self.review_stroke) != before:
            self.update()

    def move_missing(self, pos):
        tile, start, (x,y,w,h) = self.moving_box
        delta = (pos-start)/self.scale
        height,width = self.review_snapshot[0].shape[:2]
        tile.rect = (max(0,min(width-w,round(x+delta.x()))),
                     max(0,min(height-h,round(y+delta.y()))),w,h)
        self.update()

    def mouseMoveEvent(self, event):
        if self.moving_box:
            self.move_missing(event.position())
            return
        if self.review_anchor is not None:
            self.extend_stroke(event.position())
            return
        if self.notice_offset is not None:
            self.move_notice(event.position(),event.modifiers())
            return
        if self.drag_start:
            self.drag_end = (event.position().x()/self.scale, event.position().y()/self.scale)
            self.update()

    def mouseReleaseEvent(self, event):
        if self.moving_box and event.button()==Qt.MouseButton.LeftButton:
            self.move_missing(event.position())
            self.moving_box = None
            return
        if self.review_anchor is not None and event.button() == Qt.MouseButton.LeftButton:
            self.extend_stroke(event.position())
            if self.review_last is not None:
                self.review_selection.update(self.review_stroke)
            else:
                tile = self.review_at(self.review_anchor)
                if tile:
                    self.review_selection.symmetric_difference_update({tile.index})
            self.reset_stroke()
            self.finish_review_edit()
            return
        if self.notice_offset is not None:
            self.move_notice(event.position(),event.modifiers())
            self.notice_offset = None
            self.guides.clear()
            self.notice_moved.emit()
            self.drag_notice = None
            return
        if not self.drag_start:
            return
        x0, y0 = self.drag_start
        x1, y1 = event.position().x()/self.scale, event.position().y()/self.scale
        h, w = self.image.shape[:2]
        x, y = max(0, round(min(x0, x1))), max(0, round(min(y0, y1)))
        right, bottom = min(w, round(max(x0, x1))), min(h, round(max(y0, y1)))
        self.drag_start = self.drag_end = None
        if max(abs(x1-x0), abs(y1-y0))*self.scale < 5:
            if not self.region_drag and self.debug:
                hits = [(rw*rh, i) for i, (_, _, (rx, ry, rw, rh)) in enumerate(self.zones)
                        if rx <= x1/w <= rx+rw and ry <= y1/h <= ry+rh]
                if hits:
                    self.zone_picked.emit(min(hits)[1])
            self.pick_at(x1, y1)
            self.update()
            return
        if self.region_drag and right-x >= 8 and bottom-y >= 8:
            self.selected.emit((x, y, right-x, bottom-y))
        self.update()

    def tile_at(self, result, x, y):
        candidates = [t for t in result.tiles if QRectF(*t.rect).contains(x, y)] if result else []
        return min(candidates, key=lambda t: t.rect[2]*t.rect[3], default=None)

    def can_review(self):
        return (self.review_enabled and self.debug and not self.region_drag
                and self.drag_start is None and self.notice_offset is None
                and (self.review_snapshot is not None or
                     (self.image is not None and self.result is not None)))

    def review_at(self, point):
        result = self.review_snapshot[1] if self.review_snapshot else self.result
        x,y = point.x()/self.scale,point.y()/self.scale
        return next((t for t in reversed(self.missing.values()) if QRectF(*t.rect).contains(x,y)),None) or self.tile_at(result,x,y)

    def add_missing(self, point):
        if self.review_at(point):
            return
        self.freeze_review()
        image, result = self.review_snapshot[:2]
        settings = self.window().settings
        w,h = result.face_size or (settings.tile_width, settings.tile_height)
        height,width = image.shape[:2]
        w,h = min(width,round(w)),min(height,round(h))
        x = max(0,min(width-w,round(point.x()/self.scale-w/2)))
        y = max(0,min(height-h,round(point.y()/self.scale-h/2)))
        index = self.next_missing
        self.next_missing -= 1
        self.missing[index] = Tile(index,(x,y,w,h))
        self.review_selection.clear()
        self.update()

    def choose_pattern(self, targets):
        allowed = [i for i in sorted(targets) if self.review_marks.get(i)!='検出がおかしい']
        if not allowed:
            return
        self.freeze_review()
        tiles = {t.index:t for t in self.review_snapshot[1].tiles}
        tiles.update(self.missing)
        owner = self.window()
        dialog = review.PatternDialog(self,tiles[allowed[0]],self.expected_patterns.get(allowed[0]),
                                      owner.base,owner.settings.templates,len(allowed))
        if dialog.exec() and dialog.answer is not None:
            for index in allowed:
                if dialog.answer:
                    self.expected_patterns[index] = dialog.answer
                else:
                    self.expected_patterns.pop(index,None)
        dialog.deleteLater()
        self.finish_review_edit()

    def event(self,event):
        if event.type()==QEvent.Type.ToolTip and self.can_review() and self.review_anchor is None and not self.moving_box:
            tile = self.review_at(event.pos())
            if tile:
                QToolTip.showText(event.globalPos(),review.describe(tile,self.expected_patterns.get(tile.index)),self)
                return True
        return super().event(event)

    def freeze_review(self):
        if self.review_snapshot is None:
            self.review_snapshot = (self.image.copy(),copy.deepcopy(self.result),self.pair,self.pair_count)

    def finish_review_edit(self):
        if not (self.review_selection or self.review_marks or self.review_layers or self.missing or self.expected_patterns):
            self.clear_review()
        else:
            self.update()

    def eventFilter(self, obj, event):
        if event.type() != QEvent.Type.KeyPress or not self.can_review():
            return False
        key = event.key()
        digit = Qt.Key.Key_1 <= key <= Qt.Key.Key_9
        select_all = key == Qt.Key.Key_A and event.modifiers() == Qt.KeyboardModifier.ControlModifier
        if not (select_all or digit or key in (Qt.Key.Key_R,Qt.Key.Key_F) or key in REVIEW_KEYS or key == Qt.Key.Key_Escape):
            return False
        if (not isinstance(obj,QWidget) or obj.window() is not self.window()
                or not self.window().isActiveWindow() or QApplication.activePopupWidget()
                or QApplication.activeModalWidget() not in (None,self.window()) or isinstance(obj,(QLineEdit,QSpinBox,QDoubleSpinBox))
                or (not select_all and event.modifiers() & ~(Qt.KeyboardModifier.KeypadModifier | Qt.KeyboardModifier.ShiftModifier))):
            return False
        if self.moving_box:
            if key == Qt.Key.Key_Escape:
                self.moving_box[0].rect = self.moving_box[2]
                self.moving_box = None
                self.update()
            return True
        if self.review_anchor is not None:
            if key == Qt.Key.Key_Escape:
                self.reset_stroke()
                self.finish_review_edit()
            return True
        if key == Qt.Key.Key_Escape:
            if not self.review_selection:
                return False
            self.review_selection.clear()
            self.finish_review_edit()
            return True
        pos = QCursor.pos()
        if QApplication.widgetAt(pos) is not self:
            return False
        if key == Qt.Key.Key_R:
            if not event.isAutoRepeat():
                self.add_missing(self.mapFromGlobal(pos))
            return True
        if select_all:
            self.freeze_review()
            self.review_selection = {t.index for t in self.review_snapshot[1].tiles} | set(self.missing)
            self.finish_review_edit()
            return True
        targets = self.review_selection
        if not targets:
            tile = self.review_at(self.mapFromGlobal(pos))
            if not tile:
                return False
            targets = {tile.index}
        if event.isAutoRepeat():
            return True
        if key == Qt.Key.Key_F:
            self.choose_pattern(targets)
            return True
        self.freeze_review()
        for index in list(targets):
            if digit:
                if self.review_marks.get(index) != '検出がおかしい':
                    self.review_layers[index] = key - Qt.Key.Key_0
            else:
                self.set_review_mark(index,REVIEW_KEYS[key])
        self.finish_review_edit()
        return True

    def set_review_mark(self, index, label):
        if label == '検出がおかしい':
            self.expected_patterns.pop(index,None)
            if index in self.missing:
                self.missing.pop(index)
                self.review_selection.discard(index)
                self.review_marks.pop(index,None)
                self.review_layers.pop(index,None)
                return
        self.review_marks[index] = label
        if label == '検出がおかしい':
            self.review_layers.pop(index,None)

    def clear_review(self):
        self.missing.clear()
        self.moving_box = None
        self.next_missing = -1
        self.expected_patterns.clear()
        self.reset_stroke()
        self.review_selection.clear()
        self.review_marks.clear()
        self.review_layers.clear()
        self.review_snapshot = None
        if self.image is not None:
            self.set_image(self.image)
        self.update()

    def contextMenuEvent(self, event):
        if self.hud and self.image is not None and not self.region_drag:
            h,w = self.image.shape[:2]
            for part in reversed(self.hud.parts):
                if part.layout(w,h)[0].contains(event.pos().x()/self.scale,event.pos().y()/self.scale):
                    self.hud_menu.emit(part.name,event.globalPos())
                    return
        if not self.review_enabled or self.region_drag:
            return
        snapshot = self.review_snapshot
        if snapshot is None:
            if self.image is None or self.result is None or not self.debug:
                return
            snapshot = (self.image, self.result, self.pair, self.pair_count)
        tile = self.review_at(event.pos())
        if tile is None:
            return
        if self.review_snapshot is None:
            snapshot = (snapshot[0].copy(), copy.deepcopy(snapshot[1]), *snapshot[2:])
        menu = ReviewMenu(self)
        menu.digit_layer = menu.key_mark = None
        actions = {menu.addAction(label): label for label in REVIEW_MARKS}
        for action, key in zip(actions, ('Q','W','E')):
            action.setShortcut(QKeySequence(key))
            action.setShortcutVisibleInContextMenu(True)
        index = tile.index
        layers = ReviewMenu('本来の段数（数字キー1〜9）', menu)
        menu.addMenu(layers)
        menu.layers_enabled = self.review_marks.get(index) != '検出がおかしい'
        layers.setEnabled(menu.layers_enabled)
        current = self.review_layers.get(index)
        layer_actions = {}
        for level in sorted(set(range(1, 6)) | ({current} if current else set())):
            action = layers.addAction('1段目（最下段）' if level == 1 else f'{level}段目')
            action.setCheckable(True)
            action.setChecked(current == level)
            layer_actions[action] = level
        other = layers.addAction('その他の段数…')
        layers.addSeparator()
        remove_layer = layers.addAction('段数指定を取り消す')
        remove_layer.setEnabled(current is not None)
        remove = menu.addAction('この牌の指定をすべて取り消す')
        remove.setEnabled(index in self.review_marks or current is not None or index in self.expected_patterns)
        if index in self.missing:
            for action,label in actions.items():
                if label == '検出がおかしい':
                    action.setText('仮枠を削除')
        choice = menu.exec(event.globalPos())
        if menu.digit_layer is not None:
            self.review_layers[index] = menu.digit_layer
        elif menu.key_mark or choice in actions:
            self.set_review_mark(index,menu.key_mark or actions[choice])
        elif choice in layer_actions:
            self.review_layers[index] = layer_actions[choice]
        elif choice == other:
            level, ok = QInputDialog.getInt(self, '本来の段数', '段数（最下段は1）', current or 6, 1)
            if ok:
                self.review_layers[index] = level
        elif choice in (remove, remove_layer):
            self.review_layers.pop(index, None)
            if choice == remove:
                self.review_marks.pop(index, None)
                self.expected_patterns.pop(index,None)
        if self.review_selection or self.review_marks or self.review_layers or self.missing or self.expected_patterns:
            self.review_snapshot = snapshot
            self.set_image(self.image if self.image is not None else snapshot[0])
        elif self.review_snapshot is not None:
            self.clear_review()
        menu.deleteLater()
        self.update()

    def pick_at(self, x, y):
        tile = self.tile_at(self.result, x, y)
        if tile:
            self.selected_tile = tile.index
            self.tile_picked.emit(tile.index)
            return tile.index
        return None

    def mouseDoubleClickEvent(self, event):
        if self.review_snapshot is not None:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            picked = self.pick_at(event.position().x()/self.scale, event.position().y()/self.scale)
            self.drag_start = self.drag_end = None
            if picked is not None:
                self.tile_activated.emit(picked)


class Overlay(QWidget):
    def __init__(self):
        flags = (Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                 | Qt.WindowType.Tool | Qt.WindowType.WindowTransparentForInput
                 | Qt.WindowType.WindowDoesNotAcceptFocus)
        super().__init__(None, flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.result = None
        self.pair_count = 1
        self.pair = 0
        self.all_tiles = False
        self.zones = []
        self.notice = None
        self.show_blocked = self.grayscale_blocked = False
        self.gray_source = self.gray_board = None
        self.speed = None
        self.pixel_size = (1, 1)
        self.hud = None
        self.affinity = False
        self.trace = None
        self.trace_timer = QTimer(self)
        self.trace_timer.setInterval(25)
        self.trace_timer.timeout.connect(self.advance_trace)
        self.target_rects = ()
        self.target_timer = QTimer(self)
        self.target_timer.setInterval(25)
        self.target_timer.timeout.connect(self.advance_target)

    def begin_target(self, rects):
        self.target_rects = tuple(QRectF(*r) for r in rects)
        self.target_start = time.monotonic()
        self.target_timer.start()
        self.update()

    def advance_target(self):
        if time.monotonic() - self.target_start >= .42:
            self.target_timer.stop()
            self.target_rects = ()
        self.update()

    def hideEvent(self, event):
        self.target_timer.stop()
        self.target_rects = ()
        super().hideEvent(event)

    def paint_target(self, painter):
        if not self.target_rects:
            return
        elapsed = time.monotonic() - self.target_start
        for i, rect in enumerate(self.target_rects):
            t = max(0., elapsed - i*.04)
            motion = max(0., 1-t/.23)**3
            radius = min(rect.width(),rect.height())*(.31+.48*motion)
            circle = QRectF(-radius,-radius,2*radius,2*radius)
            painter.save()
            painter.translate(rect.center())
            painter.setOpacity(min(1.,max(0.,(.38-t)/.14)))
            painter.setBrush(Qt.NoBrush)
            for color,width in [('#ad06202b',5),('#4fffe1',2)]:
                painter.setPen(QPen(QColor(color),width))
                for k in range(4):
                    painter.drawArc(circle,round((15+motion*60)*16),60*16)
                    painter.drawLine(round(radius*.72),0,round(radius+6),0)
                    painter.rotate(90)
            painter.setPen(QPen(QColor('#492916'),1))
            painter.setBrush(QColor('#ffc640'))
            painter.drawEllipse(QRectF(-3,-3,6,6))
            painter.restore()

    def begin_trace(self, rects, color):
        self.trace = (tuple(QRectF(*r) for r in rects), color, None)
        self.trace_timer.stop()
        self.update()

    def fade_trace(self):
        if self.trace:
            self.trace = (*self.trace[:2], time.monotonic() + .15)
            self.trace_timer.start()
            self.update()

    def clear_trace(self):
        if self.trace:
            self.trace = None
            self.trace_timer.stop()
            self.update()

    def advance_trace(self):
        if self.trace and self.trace[2] is not None and time.monotonic() >= self.trace[2]:
            self.clear_trace()
        else:
            self.update()

    def paint_trace(self, painter):
        if not self.trace:
            return
        rects, color, end = self.trace
        painter.save()
        painter.setOpacity(1.0 if end is None else .85 * max(0., min(1., (end-time.monotonic())/.15)))
        pen = QPen(QColor(color), 3)
        if end is not None:
            pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        for rect in rects:
            painter.drawRect(rect)
        painter.drawLine(rects[0].center(), rects[1].center())
        painter.restore()

    def set_gray_source(self, image):
        if self.gray_source is image:
            return
        self.gray_source = image
        self.gray_board = None
        if image is not None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            self.gray_board = QImage(gray.data, w, h, gray.strides[0], QImage.Format.Format_Grayscale8).copy()

    def paint_blocked(self, painter):
        if not self.show_blocked or not self.result:
            return
        free = QRegion()
        blocked = []
        for tile in self.result.tiles:
            rect = QRectF(*tile.rect)
            if tile.state == '取れる' or tile.visual.get('stock'):
                free |= QRegion(rect.toAlignedRect())
            else:
                blocked.append(rect)
        painter.save()
        region = QRegion(0, 0, *self.pixel_size).subtracted(free)
        painter.setClipRegion(region)
        painter.setPen(QPen(QColor('#ffd166'), 2.5))
        for rect in blocked:
            if not self.grayscale_blocked:
                painter.drawRect(rect)
            elif self.gray_board is not None:
                painter.drawImage(rect, self.gray_board, rect)
        painter.restore()

    def place(self, rect):
        has_notice = self.notice and self.notice.text and (self.notice.phase or self.result)
        has_hints = self.result and (self.result.pairs or getattr(self.result,'advice',None) or any(
            t.visual.get('stock') or (self.all_tiles if t.state == '取れる' else self.show_blocked)
            for t in self.result.tiles))
        if not ((self.hud and self.hud.parts) or self.trace or self.target_rects or has_notice or has_hints or (self.speed and self.speed.game)):
            self.hide()
            return
        x, y, w, h = rect
        self.pixel_size = (w, h)
        self.show()
        if os.name == 'nt':
            from .capture import user
            # Extra protection; PrintWindow already captures only the target.
            self.affinity = bool(user.SetWindowDisplayAffinity(int(self.winId()), 0x11))
            user.SetWindowPos(int(self.winId()), -1, x, y, w, h, 0x0010 | 0x0040)  # NOACTIVATE
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(self.width()/self.pixel_size[0], self.height()/self.pixel_size[1])
        self.paint_blocked(painter)
        self.paint_trace(painter)
        paint_hints(painter, self.result, self.pair, self.all_tiles, pair_count=self.pair_count, green_free=self.all_tiles)
        self.paint_target(painter)
        if self.notice and self.notice.text and (self.notice.phase or self.result is not None):
            self.notice.paint(painter, *self.pixel_size)
        if self.speed:
            self.speed.paint(painter, *self.pixel_size)
        if self.hud:
            self.hud.draw(painter,*self.pixel_size)


class JobSignals(QObject):
    searching = Signal(int)
    done = Signal(int, object, object)
    failed = Signal(int, str)


class StallJob(QRunnable):
    def __init__(self,*args):
        super().__init__()
        self.args = args
        self.signals = JobSignals()

    def run(self):
        try:
            folder = stall.save(*self.args)
            self.signals.done.emit(0,folder,None)
        except Exception as exc:
            self.signals.failed.emit(0,str(exc))


def alternate_pair(blocked, queue, image, settings):
    # Only independent, already-recognised pairs from this exact snapshot.
    used = set(blocked[4])
    for entry in queue:
        faces,ref,board,_,pair = entry
        if (ref is not blocked[1] or ref.shape != image.shape or used.intersection(pair)
                or getattr(board,'reserved_move',False) or hasattr(board,'require_empty')
                or len(faces) != 2 or any(t.visual.get('stock') for t in faces)):
            continue
        if (len(autoplay.click_targets(board,pair,settings,image.shape)) == 2
                and all(continuation.unchanged(ref,image,t) for t in faces)):
            return entry
    return None


class AlternateJob(QRunnable):
    def __init__(self, generation, blocked, queue, image, settings):
        super().__init__()
        self.generation = generation
        self.args = blocked,tuple(queue),image,settings
        self.signals = JobSignals()

    def run(self):
        try:
            candidate = alternate_pair(*self.args)
        except Exception as error:
            self.signals.failed.emit(self.generation,str(error))
            return
        if candidate is not None:
            self.signals.done.emit(self.generation,self.args[0],candidate)


class ContinuationJob(QRunnable):
    def __init__(self, stop, board, prefix, reference, image, settings):
        super().__init__()
        self.stop = stop
        self.args = board,prefix,reference,image,settings,stop.is_set
        self.signals = JobSignals()

    def run(self):
        try:
            entries = continuation.extend(*self.args)
            self.signals.done.emit(0,self.stop,(entries,None))
        except Exception as exc:
            self.signals.done.emit(0,self.stop,([],str(exc)))


class SuccessJob(QRunnable):
    def __init__(self, root, attempts, image, result, limit):
        super().__init__()
        self.args = root,attempts,image,result,limit,time.monotonic()
        self.signals = JobSignals()

    def run(self):
        root,attempts,image,result,limit,now = self.args
        message = ''
        try:
            samples = [sample for a in attempts if (sample:=success.verify(a,image,result,now))]
            if samples:
                message = success.save(root,samples,limit)
        except Exception as error:
            message = f'取得成功記録の保存に失敗しました。{error}'
        self.signals.done.emit(0,message,None)


class CaseJob(QRunnable):
    def __init__(self, root, image, data, limit):
        super().__init__()
        self.args = root,image,data,limit
        self.signals = JobSignals()

    def run(self):
        from .improve import collect
        try:
            message = collect(*self.args)
        except Exception as error:
            message = f'自動収集に失敗しました。{error}'
        self.signals.done.emit(0,message,None)


class PlanJob(QRunnable):
    def __init__(self, result, settings, stop):
        super().__init__()
        self.original = result
        self.board = copy.copy(result)
        self.board.tiles = [copy.copy(t) for t in result.tiles]
        self.board.pairs = result.pairs.copy()
        self.board.candidate_pairs = getattr(result,'candidate_pairs',result.pairs).copy()
        self.settings = copy.copy(settings)
        self.stop = stop
        self.signals = JobSignals()

    def run(self):
        if self.stop.is_set():
            return
        try:
            plan = planner.search(self.board, self.settings, self.stop.is_set)
            if not self.stop.is_set():
                self.signals.done.emit(0,self.original,(self.stop,plan))
        except Exception as exc:
            if not self.stop.is_set():
                self.signals.failed.emit(0,str(exc))


class TimelineJob(QRunnable):
    def __init__(self, target, snapshot, number):
        super().__init__()
        self.args = target, snapshot, number
        self.signals = JobSignals()

    def run(self):
        target, _, number = self.args
        try:
            timeline.export(*self.args)
            self.signals.done.emit(number, target, None)
        except Exception as exc:
            self.signals.failed.emit(number, str(exc))


class FailureLog(QRunnable):
    def __init__(self, *args):
        super().__init__()
        self.args = args
        self.signals = JobSignals()

    def run(self):
        try:
            save_attempt(*self.args)
        except Exception as exc:
            self.signals.failed.emit(0, str(exc))


def predict_capture(settings):
    return (settings.fast_settle and settings.early_capture and settings.predict_settle
            and not settings.check_failure)


class SettlePrediction:
    """Learn the start of the last stable run, never authorize an action."""
    def __init__(self):
        self.delay = 24
        self.started = self.stable_since = None
        self.local = None

    def local_wait(self, before, image, tiles, age):
        # A local comparison may veto an early sample, never accept one.
        if not 0 <= age < .28 or before.shape != image.shape:
            return False
        patches = []
        unchanged = False
        for tile in tiles:
            x,y,w,h = map(round,tile.rect)
            if not (0 <= x < x+w <= image.shape[1] and 0 <= y < y+h <= image.shape[0]):
                return False
            old = before[y:y+h,x:x+w]
            new = image[y:y+h,x:x+w]
            unchanged |= cv2.norm(old,new,cv2.NORM_INF) == 0
            patches.append(cv2.resize(new,(32,40),interpolation=cv2.INTER_AREA))
        moving = self.local is not None and any(
            sum(cv2.mean(cv2.absdiff(a,b))[:3]) > 12 for a,b in zip(self.local,patches))
        self.local = None if unchanged else patches
        return unchanged or moving

    def begin(self, now):
        self.started = now
        self.local = None
        self.stable_since = None

    def observe(self, now, count, ready):
        if self.started is None:
            return
        if now < self.started:
            return
        if now-self.started > .8:
            self.started = None
            return
        if count == 1:
            self.stable_since = now
        if ready:
            if self.stable_since is not None:
                sample = (self.stable_since-self.started)*1000
                # A stable first probe is an upper bound. Probe earlier next time.
                target = sample-12
                self.delay = round(max(15,min(200,.6*self.delay+.4*target)))
            self.started = None


def measured(meter, name, call, *args):
    return meter.measure(name,call,*args) if isinstance(meter,AutoMeter) else call(*args)


def take_frame(meter, purpose, call, *args):
    if isinstance(meter,AutoMeter):
        return meter.measure('画面取得',call,*args,purpose=purpose)
    return call(*args)


class CaptureJob(QRunnable):
    live = False
    purpose = '通常監視'
    meter = None

    def __init__(self, token, provider, hwnd, settings):
        super().__init__()
        self.token, self.provider, self.hwnd, self.settings = token, provider, hwnd, settings
        self.signals = JobSignals()

    def run(self):
        try:
            start = time.perf_counter()
            grab = self.provider.capture
            if self.live and isinstance(self.provider,AdaptiveCapture):
                grab = lambda hwnd,roi: self.provider.monitor_live(hwnd,roi,self.settings.ignored_regions)
            frame = take_frame(self.meter,self.purpose,grab,self.hwnd,self.settings.roi)
            self.signals.done.emit(self.token, frame, (time.perf_counter()-start)*1000)
        except Exception as exc:
            self.signals.failed.emit(self.token, str(exc))


class AnalyzeJob(QRunnable):
    meter = None
    draft_board_only = False
    reuse_board = None
    speculative = False

    def __init__(self, token, image, settings, base, cache, capture_ms):
        self.cache, self.capture_ms = cache, capture_ms
        super().__init__()
        self.token, self.image, self.settings, self.base = token, image, settings, base
        self.signals = JobSignals()

    def run(self):
        measured(self.meter,'画像認識',self.analyze)

    def analyze(self):
        try:
            start = time.perf_counter()
            thread_start = time.thread_time()
            signature = self.cache.signature
            reader = Recognizer(self.settings, self.base, self.cache)
            reader.draft_board_only = self.draft_board_only
            if self.reuse_board is not None and self.cache.signature == signature:
                reader.reuse_board = self.reuse_board
            preparation = (time.perf_counter()-start)*1000
            result = reader.analyze(
                self.image, lambda: self.signals.searching.emit(self.token))
            if not self.speculative:
                if isinstance(self.meter,AutoMeter) and getattr(reader,'import_hits',0):
                    self.meter.imports(used=reader.import_hits)
                self.cache.draft_keys.clear()
            result.scan_cpu = min(1,(time.thread_time()-thread_start)/max(.000001,time.perf_counter()-start))
            result.elapsed_ms += preparation
            if self.settings.speed_details:
                result.performance.update(preparation_ms=round(preparation, 2),
                                          capture_ms=round(self.capture_ms, 2),
                                          total_ms=round(result.elapsed_ms, 2))
            self.signals.done.emit(self.token, self.image, result)
        except Exception as exc:
            self.signals.failed.emit(self.token, str(exc))


class MiniBoard(QWidget):
    def __init__(self, owner):
        super().__init__(owner, Qt.WindowType.Tool | Qt.WindowType.WindowStaysOnTopHint |
                         Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle('取得可否')
        self.setObjectName('miniBoard')
        self.speed = None
        self.scroll = QScrollBar(Qt.Orientation.Vertical, self)
        self.scroll.valueChanged.connect(self.update)
        self.scroll.hide()
        self.faces = []
        self.setMinimumSize(160, 150)
        self.image = self.result = None
        self.resize(420, 300)
        self.layout_faces()

    def sync(self, image, result):
        if self.image is not image or self.result is not result:
            self.image, self.result = image, result
            self.faces = self.free_faces(result)
            self.layout_faces()
            self.update()

    @staticmethod
    def free_faces(result):
        groups = {}
        for tile in result.tiles if result else ():
            if tile.state != '取れる':
                continue
            # Unknown faces have no reliable common identity.
            key = (0, tile.pattern) if tile.pattern else (1, tile.index)
            sample, count = groups.get(key, (tile, 0))
            groups[key] = (sample, count + 1)
        return [groups[key] for key in sorted(groups)]

    def layout_faces(self):
        cell_w, cell_h = 52, 42
        self.board_height = 0
        self.board_scale = 1.
        if self.image is not None:
            h, w = self.image.shape[:2]
            self.board_scale = min(1., self.width()/w, (self.height()-cell_h)/h)
            self.board_height = round(h*self.board_scale)
        panel = self.height() - self.board_height
        bar_w = self.scroll.sizeHint().width()
        self.columns = max(1, (self.width()-bar_w) // cell_w)
        rows = (len(self.faces) + self.columns - 1) // self.columns
        self.scroll.setGeometry(self.width()-bar_w, self.board_height, bar_w, panel)
        self.scroll.setRange(0, max(0, rows * cell_h - panel))
        self.scroll.setPageStep(panel)
        self.scroll.setSingleStep(cell_h)
        self.scroll.setVisible(rows * cell_h > panel)

    def wheelEvent(self, event):
        if event.position().y() >= self.board_height and self.scroll.maximum():
            QApplication.sendEvent(self.scroll, event)
            return
        super().wheelEvent(event)

    def resizeEvent(self, event):
        self.layout_faces()
        super().resizeEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().base())
        if self.image is None:
            return
        h, w = self.image.shape[:2]
        board = pixmap(self.image)
        scale = self.board_scale
        painter.save()
        painter.translate((self.width()-scale*w)/2, 0)
        painter.scale(scale, scale)
        painter.drawPixmap(0, 0, board)
        if self.result:
            for tile in self.result.tiles:
                color = {'取れる': '#58e68b', '取れない': '#f97373'}.get(tile.state, '#ffd166')
                painter.setPen(QPen(QColor(color), max(2, 1.5/scale)))
                painter.drawRect(QRectF(*tile.rect))
        painter.restore()
        if self.speed:
            self.speed.paint(painter, self.width(), self.board_height, mini=True)
        painter.setClipRect(0, self.board_height, self.width(), self.height()-self.board_height)
        for i, (tile, count) in enumerate(self.faces):
            x = (i % self.columns) * 52 + 2
            y = self.board_height + (i // self.columns) * 42 - self.scroll.value() + 2
            if y + 38 <= self.board_height or y >= self.height():
                continue
            _, _, tw, th = tile.rect
            ratio = min(30/max(1, tw), 38/max(1, th))
            painter.drawPixmap(QRectF(x, y, tw*ratio, th*ratio), board, QRectF(*tile.rect))
            badge=QRectF(x+25,y+19,25,19)
            painter.setPen(Qt.NoPen)
            painter.setBrush(self.palette().highlight())
            painter.drawRoundedRect(badge,7,7)
            painter.setPen(self.palette().highlightedText().color())
            painter.drawText(badge,Qt.AlignmentFlag.AlignCenter,f'×{count}')


def same_queue_tile(a, b):
    x, y, w, h = a.rect
    u, v, width, height = b.rect
    return (a.pattern == b.pattern and abs(u+width/2-x-w/2) < .2*w
            and abs(v+height/2-y-h/2) < .2*h)


class MainWindow(QMainWindow):
    HEADERS = ['ID', '画像x', '画像y', '幅', '高さ', '柄ID (?=不明)', '信頼度', '盤面x', '盤面y', '段数 (?=不明)', '状態', '理由 / 上の牌', '試験・相対段（基準=0）']

    def __init__(self, config_path):
        super().__init__()
        if os.name == 'nt' and not getattr(QApplication.instance(), '_helper_font_set', False):
            font_path = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts' / 'meiryo.ttc'
            if font_path.exists():
                font_id = QFontDatabase.addApplicationFont(str(font_path))
                families = QFontDatabase.applicationFontFamilies(font_id)
                if families:
                    QApplication.instance().setFont(QFont(families[0], 9))
            QApplication.instance()._helper_font_set = True
        self.config_path = Path(config_path).resolve()
        self.base = self.config_path.parent
        self.settings = Settings.load(self.config_path)
        self.appearance = appearance.install(self.settings.app_theme)
        self.session = Session()
        self.auto_meter = self.last_auto_meter = None
        self.batch_wake = QTimer(self)
        self.batch_wake.setSingleShot(True)
        self.batch_wake.setTimerType(Qt.TimerType.PreciseTimer)
        self.batch_wake.timeout.connect(self.wake_auto)
        self.sounds = Sounds(self)
        self.combo = Combo()
        self.timeline = timeline.Timeline()
        self.success_pending = deque(maxlen=32)
        self.success_jobs = 0
        self.case_busy = False
        self.case_after = 0.
        self.timeline_pool = QThreadPool(self)
        self.timeline_pool.setMaxThreadCount(1)
        self.timeline_busy = False
        self.gate = StabilityGate(self.settings)
        self.provider = AdaptiveCapture(self.settings.capture_mode)
        self.draft_control = projection.DraftThrottle()
        self.capture_baseline = (0,0,0)
        self.stream_baseline = (0,0)
        self.retry_observation = None
        self.chain_stop = None
        self.chain_retry = None
        self.plan_pool = QThreadPool(self)
        self.plan_pool.setMaxThreadCount(1)
        self.plan_stop = Event()
        self.reservation = None
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.draft_pool = QThreadPool(self)
        self.draft_pool.setMaxThreadCount(1)
        self.draft = self.local_check = None
        self.draft_serial = 0
        self.draft_attempt = None
        self.generation = 0
        self.busy = False
        self._running = False
        self.hwnd = None
        self.image = self.result = self.frame = None
        self.last_debug = None
        self.source = 'file'
        self.last_geometry = None
        self.batch_slots = None
        self.held_batch_result = None
        self.zero_held = False
        self.number_keys_down = None
        self.pending_pair_click = False
        self.key_snapshot = None
        self.preview_deadline = 0.0
        self.validated_frame = False
        self.overlay = Overlay()
        self.hud = hud.Dashboard()
        self.hud.toggle.connect(self.toggle_hud_auto)
        self.hud.configure(self.settings)
        self.overlay.all_tiles = self.settings.show_free_on_main
        self.overlay.show_blocked = self.settings.show_blocked_on_main
        self.overlay.grayscale_blocked = self.settings.grayscale_blocked
        self.setWindowTitle('Mahjong Helper　麻雀ヘルパー')
        size = [self.settings.initial_width, self.settings.initial_height]
        if self.settings.remember_size and len(self.settings.last_size) == 2:
            size = self.settings.last_size
        self.resize(*size)
        root = QWidget()
        layout = QVBoxLayout(root)
        self.setCentralWidget(root)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.windows = QComboBox()
        self.windows.setMinimumWidth(100)
        self.windows.setMaximumWidth(230)
        self.windows.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.windows.setMinimumContentsLength(9)
        self.windows.setAccessibleName('対象ウィンドウ')
        row.addWidget(self.windows,2)
        refresh = self.button(row, '↻', self.refresh_windows)
        self.button(row, '取得', self.select_window)
        regions = QPushButton('領域設定')
        row.addWidget(regions)
        menu = QMenu(regions)
        regions.setMenu(menu)
        menu.addAction('盤面の範囲を設定', lambda: self.safe(self.reset_region))
        for key, label in [('ignored_regions', '無視領域'), ('stock_regions', '保有マス')]:
            menu.addAction(label+'を追加', lambda checked=False, k=key: self.safe(lambda: self.edit_zone(k)))
        self.play_button = self.button(row, '▶', self.toggle_playback)
        next_button = self.button(row, '→', self.next_pair)
        self.raw_box = QCheckBox('元画像のみ')
        self.raw_box.toggled.connect(self.display_options)
        row.addWidget(self.raw_box)
        row.addStretch()
        self.quick_folder = None
        self.quick_number = 1
        self.mini = MiniBoard(self)
        self.mini_button = self.button(row, '常に表示', self.toggle_mini)
        self.mini_button.setVisible(self.settings.mini_window_enabled)
        self.quick_button = self.button(row, 'クイックデバッグ', self.quick_debug)
        self.quick_button.setVisible(self.settings.debug_mode)
        table_button = QPushButton('表を表示')
        table_button.setCheckable(True)
        table_button.setAccessibleName('表')
        table_button.setProperty('tool',True)
        table_button.setFixedWidth(36)
        table_button.setToolTip('表を表示')
        table_button.setText('')
        self.appearance.tool_icon(table_button)
        row.addWidget(table_button)
        gear = self.button(row, '⚙', self.edit_settings)
        for button, name in ((refresh, '一覧更新'), (gear, '設定'),
                             (self.play_button, '開始'), (next_button, '次のペア')):
            button.setAccessibleName(name)
            button.setToolTip(name)
            button.setFixedSize(36, 32)
            button.setText('')
            button.setProperty('tool',True)
            if button is self.play_button:
                button.setProperty('role','primary')
            self.appearance.tool_icon(button)
        for position in range(row.count()):
            control = row.itemAt(position).widget()
            if control is not None:
                control.setFixedHeight(32)
        self.selecting_region = False
        self.original_image = None
        self.pair_banner = QLabel('対象を選び「取得」を押すと、ここにペアの情報が表示されます。')
        self.pair_banner.setWordWrap(True)
        self.pair_banner.setProperty('role','banner')
        layout.addWidget(self.pair_banner)
        split = QSplitter(Qt.Orientation.Vertical)
        layout.addWidget(split, 1)
        self.canvas = Canvas()
        QApplication.instance().installEventFilter(self.canvas)
        self.quick_button.setToolTip('R 検出漏れ / F 柄指定 / Q 取れる / W 取れない / E 誤検出 / 1〜9 段数。Ctrl＋Aで全選択、Shift＋クリックで個別選択、Shift＋ドラッグでなぞった牌を追加、Escで選択解除。')
        self.canvas.review_enabled = self.settings.debug_mode
        self.canvas.notice = self.overlay.notice = PairNotice(self.settings)
        self.cache = RecognitionCache()
        self.autoplay = autoplay.AutoPlay()
        self.planning_board = None
        self.attempts = Attempts()
        self.capture_ms = 0.
        self.canvas.hud = self.overlay.hud = self.hud
        self.speed = self.canvas.speed = self.mini.speed = self.overlay.speed = SpeedDisplay(self.settings)
        self.canvas.hud_menu.connect(self.edit_hud_part)
        self.canvas.notice_moved.connect(self.save_notice_position)
        self.canvas.selected.connect(self.selection)
        self.canvas.tile_picked.connect(self.pick_tile)
        self.canvas.tile_activated.connect(lambda index: self.safe(self.register_selected_template))
        scroll = BoardScrollArea()
        scroll.setWidget(self.canvas)
        scroll.setAlignment(Qt.AlignCenter)
        split.addWidget(scroll)
        self.table = QTableWidget(0, len(self.HEADERS))
        self.table.setAlternatingRowColors(True)
        self.table.setHorizontalHeaderLabels(self.HEADERS)
        self.table.itemChanged.connect(self.table_changed)
        self.table.itemSelectionChanged.connect(self.table_selection_changed)
        split.addWidget(self.table)
        split.setSizes([560, 220])
        self.table.hide()
        self.table_pending = False
        self.mini_due = self.preview_due = 0.
        table_button.toggled.connect(self.ensure_table)
        table_button.toggled.connect(self.table.setVisible)
        table_button.toggled.connect(lambda shown: table_button.setToolTip('表を隠す' if shown else '表を表示'))
        selection_row = QHBoxLayout()
        layout.addLayout(selection_row)
        self.tile_preview = QLabel('牌をクリックして選択')
        self.tile_preview.setFixedSize(80, 80)
        self.tile_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.tile_preview.setWordWrap(True)
        selection_row.addWidget(self.tile_preview)
        self.selection_info = QLabel('画像の牌または表の行をクリックして選択。\n牌をダブルクリックすると登録画面を開けます。')
        self.selection_info.setWordWrap(True)
        selection_row.addWidget(self.selection_info, 1)
        zone_row = QHBoxLayout()
        layout.addLayout(zone_row)
        zone_row.addWidget(QLabel('登録領域'))
        self.zone_list = QComboBox()
        self.zone_list.setAccessibleName('登録領域')
        self.zone_list.setPlaceholderText('領域を選択')
        zone_row.addWidget(self.zone_list)
        self.delete_zone_button = self.button(zone_row, '選択領域を削除', self.delete_zone)
        zone_row.addStretch()
        self.zone_list.currentIndexChanged.connect(self.select_zone)
        self.canvas.zone_picked.connect(self.zone_list.setCurrentIndex)
        self.reload_zones()
        self.status = QLabel('待機中')
        self.status.setWordWrap(True)
        self.status.setProperty('role','muted')
        self.speed_label = QLabel()
        self.speed_label.setProperty('role','muted')
        self.speed_label.setWordWrap(True)
        self.speed_label.setVisible(self.settings.speed_main)
        layout.addWidget(self.speed_label)
        self.auto_report = QPushButton()
        self.auto_report.hide()
        self.auto_report.clicked.connect(self.show_auto_report)
        layout.addWidget(self.auto_report)
        self.stall_monitor = stall.Monitor()
        self.stall_before = None
        self.stall_label = QLabel()
        self.stall_label.setWordWrap(True)
        self.stall_label.hide()
        layout.addWidget(self.stall_label)
        layout.addWidget(self.status)
        self.refresh_windows()
        self.timer = QTimer(self)
        self.fast_window = None
        self.chain_timing = ChainTiming()
        self.stock_timing = StockTiming()
        self.prediction = SettlePrediction()
        self.early_pool = QThreadPool(self)
        self.early_pool.setMaxThreadCount(1)
        self.early_sample = None
        self.capture_started = float("-inf")
        self.early_timer = QTimer(self)
        self.early_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.early_timer.setSingleShot(True)
        self.early_timer.timeout.connect(self.prefetch_board)
        self.timer.timeout.connect(self.tick)
        self.timer.start(self.settings.interval_ms)
        self.follow = QTimer(self)
        self.follow.timeout.connect(self.follow_target)
        self.follow.timeout.connect(self.sync_mini)
        self.follow.start(80)
        self.number_keys_down = set()
        self.held_batch_result = None
        self.zero_held = False
        self.batch_source = None
        self.tray_retry = None
        self.batch_started = float('-inf')
        self.number_timer = QTimer(self)
        self.number_timer.timeout.connect(self.check_stall)
        self.number_timer.timeout.connect(self.poll_pair_keys)
        self.number_timer.start(25)
        QShortcut(QKeySequence('Ctrl+Right'), self, activated=self.next_pair)
        QShortcut(QKeySequence('Ctrl+Space'), self, activated=self.pause)

    def button(self, row, label, callback):
        button = QPushButton(label)
        button.clicked.connect(lambda checked=False: self.safe(callback))
        row.addWidget(button)
        return button

    def safe(self, callback):
        try:
            callback()
        except Exception as exc:
            QMessageBox.warning(self, '処理できません', str(exc))

    def recording(self):
        return self.settings.debug_mode and self.settings.timeline_debug

    def check_stall(self):
        try:
            self.stall_monitor.poll(self)
        except Exception as exc:
            self.status.setText(f'オート診断を実行できませんでした。{exc}')

    def refresh_stalled_board(self):
        # Force a fresh capture and stable gate before rebuilding the recognition cache.
        self.draft = None
        self.draft_attempt = self.generation
        self.plan_stop.set()
        self.cancel_chain()
        self.end_fast_window()
        self.local_check = None
        self.gate.reset()
        self.validated_frame = False
        self.cache = RecognitionCache()
        self.log_event('停滞時のキャッシュなし再認識')
        self.submit_capture()

    def save_stall(self,reason,elapsed,action):
        prior = getattr(self,'stall_before',None)
        if not prior and self.validated_frame and self.last_debug and self.last_debug[1] is self.result:
            prior = self.last_debug[:2]
        image,board = prior or (self.image,None)
        preview = pixmap(image)
        painter = QPainter(preview)
        try:
            paint_hints(painter,board,0,True,labels=True,pair_count=self.settings.pair_count)
        finally:
            painter.end()
        from .scoring import recognition_settings
        data = board.to_dict() if board else dict(tiles=[],pairs=[])
        data.update(app_version=__version__,recognition_settings=recognition_settings(self.settings),
                    stall=dict(time=stall.timestamp(),reason=reason,seconds=round(elapsed,3),
                               last_action=action,recognized=board is not None,
                               queue_length=len(self.batch_slots or ()),
                               held_moves=self.autoplay.moved,capacity=self.settings.stock_capacity,
                               candidates=getattr(board,'candidate_pairs',[]),
                               before_filter=getattr(board,'raw_pairs',[]),
                               exclusions=stall.exclusions(board,self.settings) if board else [],
                               lookahead=getattr(board,'plan_info',{}),
                               advice=getattr(board,'advice',None)))
        extra = None
        if hasattr(self,'base'):
            data['stall']['source'] = '直前の確定盤面' if prior else '確定前の観測画像'
            prior_data = (image.copy(),copy.deepcopy(data)) if prior else None
            extra = (self.image.copy(),prior_data,copy.deepcopy(self.settings),self.base)
        job = StallJob(self.debug_directory(),image.copy(),preview.toImage(),copy.deepcopy(data),extra)
        job.signals.done.connect(self.stall_saved)
        job.signals.failed.connect(self.stall_error)
        self.timeline_pool.start(job)

    def stall_saved(self,token,path,unused):
        self.stall_label.setToolTip(str(path))
        self.status.setText(f'オート停滞を記録しました。{path}')

    def stall_error(self,token,message):
        self.status.setText(f'停滞の保存に失敗しました。{message}')

    def log_event(self, label, **detail):
        panel = getattr(self,'hud',None)
        if isinstance(panel,hud.Dashboard):
            if label=='オート開始':
                panel.stats.start = time.monotonic()
                panel.stats.duration = None
                panel.stats.times.clear()
            elif label=='オート停止':
                panel.stats.start = None
        if isinstance(panel,hud.Dashboard) and panel.record(label,detail):
            if any(part.name=='history' for part in panel.parts):
                self.canvas.update()
                self.overlay.update()
        monitor = getattr(self,'stall_monitor',None)
        if monitor is not None:
            monitor.action = label
        if self.recording():
            self.timeline.note(label, **detail)

    def invalidate(self, clear=False):
        self.stall_before = None
        self.hud.dismiss()
        self.hud.stats.pending.clear()
        self.hud.stats.start = None
        if clear:
            self.hud.clear_data()
        self.finish_auto_meter()
        if isinstance(self.provider,AdaptiveCapture):
            self.provider.suspend()
        self.success_pending.clear()
        self.tray_retry = None
        self.combo.reset()
        self.autoplay = autoplay.AutoPlay()
        self.planning_board = None
        self.session.pending.clear()
        self.batch_source = None
        if clear:
            self.timeline.clear()
        elif self.reservation:
            self.log_event('予約解除', reason='一時停止')
        self.plan_stop.set()
        self.reservation = None
        self.attempts = Attempts()
        self.overlay.clear_trace()
        self.cancel_chain()
        self.chain_timing = ChainTiming()
        self.stock_timing = StockTiming()
        self.prediction = SettlePrediction()
        self.end_fast_window()
        if clear:
            self.cache = RecognitionCache()
        self.batch_slots = None
        self.held_batch_result = None
        self.zero_held = False
        self.number_keys_down = None
        self.pending_pair_click = False
        self.key_snapshot = None
        self.canvas.notice.phase = 'idle'
        self.canvas.update()
        self.clear_pair_preview()
        self.generation += 1
        self.overlay.hide()
        self.overlay.result = None
        self.validated_frame = False
        self.gate.reset()
        if clear:
            self.canvas.notice.count = 0
            self.result = self.canvas.result = None
            self.canvas.selected_tile = None
            self.tile_preview.clear()
            self.table.setRowCount(0)
            self.canvas.update()
            self.pair_banner.setText('ペア線：' + pair_status(None))

    def toggle_mini(self):
        self.mini.setVisible(not self.mini.isVisible())
        self.sync_mini()

    def sync_mini(self):
        if self.mini.isVisible():
            now = time.monotonic()
            if self.zero_held and now < self.mini_due:
                return
            self.mini_due = now + .20 if self.zero_held else 0.
            self.mini.sync(self.canvas.image, self.canvas.result)

    def refresh_windows(self):
        self.windows.clear()
        for hwnd, title in list_windows():
            if hwnd != int(self.winId()) and hwnd != int(self.overlay.winId()):
                self.windows.addItem(title, hwnd)
        index = self.windows.findText(self.settings.window_title)
        if index >= 0:
            self.windows.setCurrentIndex(index)

    def select_window(self):
        self.selecting_region = self.canvas.region_drag = False
        self.pause()
        self.invalidate(True)
        self.hwnd = self.windows.currentData()
        if not self.hwnd:
            raise ValueError('対象ウィンドウを選択してください')
        if isinstance(self.provider,AdaptiveCapture):
            self.provider.configure(self.settings.capture_mode)
        self.settings.window_title = self.windows.currentText()
        self.settings.save(self.config_path)
        self.source = 'live'
        self.frame = None
        self.submit_capture()

    def edit_zone(self, key):
        if self.image is None or self.busy:
            raise ValueError('盤面を取得し、認識が完了してから設定してください')
        self.pause()
        self.selecting_region = key
        self.canvas.region_drag = True
        label = '無視する範囲' if key == 'ignored_regions' else '保有マス'
        self.status.setText(label + 'をドラッグして囲んでください。')

    def reload_zones(self):
        entries = zone_entries(self.settings)
        self.canvas.zones = entries
        self.zone_list.clear()
        for key, index, _ in entries:
            self.zone_list.addItem(f'{dict(ZONE_TYPES)[key]} {index+1}')
        self.zone_list.setCurrentIndex(-1)
        self.select_zone(-1)
        self.overlay.update()

    def select_zone(self, index):
        self.canvas.selected_zone = index
        self.delete_zone_button.setEnabled(index >= 0)
        self.canvas.update()

    def delete_zone(self):
        index = self.zone_list.currentIndex()
        if index < 0:
            return
        if self.busy:
            raise ValueError('画像処理の完了後に操作してください')
        key, number, _ = self.canvas.zones[index]
        candidate = copy.deepcopy(self.settings)
        del getattr(candidate, key)[number]
        candidate.save(self.config_path)
        self.settings = candidate
        self.gate = StabilityGate(candidate)
        self.selecting_region = self.canvas.region_drag = False
        self.reload_zones()
        self.recognize()

    def reset_region(self):
        if self.source == 'file' and self.image is None:
            raise ValueError('先に画像を開くか、対象を取得してください')
        candidate = copy.deepcopy(self.settings)
        candidate.ignored_regions.clear()
        candidate.stock_regions.clear()
        if self.source == 'live':
            candidate.roi = [0., 0., 1., 1.]
        candidate.save(self.config_path)
        self.settings = candidate
        self.gate = StabilityGate(candidate)
        self.reload_zones()
        self.pause()
        self.invalidate(True)
        self.frame = None
        self.selecting_region = self.canvas.region_drag = True
        if self.source == 'live':
            self.image = self.canvas.image = None
            self.canvas.update()
            self.capture_reset_region(self.generation)
        else:
            if self.original_image is None:
                self.original_image = self.image
            self.image = self.original_image
            self.canvas.set_image(self.image)
        self.status.setText('画像全体から盤面の範囲をドラッグしてください。')

    def capture_reset_region(self, token):
        if token != self.generation:
            return
        if self.busy:
            QTimer.singleShot(50, lambda: self.capture_reset_region(token))
        else:
            self.submit_capture()

    def position_hud(self,key,cfg):
        from PySide6.QtWidgets import QFormLayout
        h,w = self.canvas.image.shape[:2]
        part = next(q for q in self.hud.parts if q.name==key)
        old = list(part.position)
        box = part.layout(w,h)[0].toRect()
        dialog = QDialog(self)
        dialog.setWindowTitle('位置調整　'+hud.NAMES.get(key,'オート'))
        form = QFormLayout(dialog)
        form.addRow(QLabel('盤面左上からの距離（1px単位）'))
        controls = []
        for name,n,v in [('X',w-box.width(),box.x()),('Y',h-box.height(),box.y())]:
            field = appearance.Number()
            field.setRange(0,max(0,n))
            field.setSuffix(' px')
            field.setValue(v)
            controls.append(field)
            form.addRow(name,field)
        def move():
            part.position = [field.value()/field.maximum() if field.maximum() else old[i]
                             for i,field in enumerate(controls)]
            self.canvas.update()
        for field in controls:
            field.valueChanged.connect(move)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save|QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText('保存')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('キャンセル')
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        try:
            if not dialog.exec():
                return False
            move()
            if key=='line':
                cfg.hud_position = part.position
            else:
                cfg.hud_positions[key] = part.position
            return True
        finally:
            part.position = old
            self.canvas.update()

    def edit_hud_part(self,key,pos):
        from PySide6.QtWidgets import QColorDialog
        cfg = copy.deepcopy(self.settings)
        menu = QMenu(self.canvas)
        menu.addSection(hud.NAMES.get(key,'オートスイッチ'))
        size = cfg.hud_sizes.get(key,100)
        up = menu.addAction(f'拡大　{size}% → {min(200,size+10)}%')
        down = menu.addAction(f'縮小　{size}% → {max(50,size-10)}%')
        up.setEnabled(size<200)
        down.setEnabled(size>50)
        sizes = menu.addMenu('倍率')
        choices = {sizes.addAction(f'{v}%'):v for v in range(50,201,10)}
        choices.update({up:min(200,size+10),down:max(50,size-10)})
        color = menu.addAction('表示色を選択…')
        inherit = menu.addAction('テーマ色に戻す')
        theme = menu.addMenu('この部品のデザイン')
        themes = {theme.addAction(v):k for k,v in hud.designs(key).items()}
        sources = {}
        if key in ('wave','spectrum'):
            source = menu.addMenu('再生出力（音声グラフ共通）')
            sources = {source.addAction(label):value for label,value in self.output_options()}
        for group,current in ((choices,size),(themes,cfg.hud_designs.get(key,'classic')),(sources,cfg.hud_output)):
            for item,value in group.items():
                if value==current:
                    item.setCheckable(True)
                    item.setChecked(True)
        adjust = menu.addAction('位置を調整（1px単位）…')
        reset = menu.addAction('位置を初期化')
        hide = menu.addAction('非表示にする')
        action = menu.exec(pos)
        menu.deleteLater()
        if not action:
            return
        if action in choices:
            cfg.hud_sizes[key] = choices[action]
        elif action in themes:
            cfg.hud_designs[key] = themes[action]
        elif action in sources:
            cfg.hud_output = sources[action]
        elif action==color:
            value = QColorDialog.getColor(QColor(cfg.hud_colors.get(key,hud.palette(cfg.hud_designs.get(key),cfg.hud_theme)[1])),self,'表示色')
            if not value.isValid():
                return
            cfg.hud_colors[key] = value.name()
        elif action==inherit:
            cfg.hud_colors.pop(key,None)
        elif action==adjust:
            if not self.position_hud(key,cfg):
                return
        elif action==reset:
            if key=='line':
                cfg.hud_position = Settings().hud_position
            else:
                cfg.hud_positions[key] = Settings().hud_positions[key]
        elif action==hide:
            if key=='auto':
                cfg.hud_auto = False
            else:
                cfg.hud_charts.remove(key)
        cfg.save(self.config_path)
        self.settings = cfg
        self.hud.configure(cfg)
        if not cfg.hud_auto:
            self.hud.dismiss()
        self.hud.update()
        self.canvas.update()
        self.overlay.update()

    def output_options(self):
        try:
            names = hud.loopback.outputs()
        except Exception:
            names = []
        current = self.settings.hud_output
        items = [('Windows の既定の出力','')] + [(n,n) for n in names]
        apps = hud.loopback.applications()
        items.extend(('アプリ　'+n,'app:'+n) for n in sorted(apps,key=str.lower))
        if current and current not in dict(items).values():
            items.append(('未接続　'+current,current))
        return items

    def toggle_hud_auto(self):
        from .capture import pressed_pair_numbers
        if self.hud.latched:
            self.hud.stop()
            self.hud.block_zero = 0 in pressed_pair_numbers()
        elif (self.settings.hud_auto and self.running and self.source=='live'
              and active(self.hwnd) and not self.zero_held and not pressed_pair_numbers()
              and not self.pending_pair_click and not self.selecting_region):
            self.number_keys_down = set()
            self.hud.latched = True
            self.hud.update()
        self.poll_pair_keys()

    def save_notice_position(self):
        part = self.canvas.drag_notice
        if isinstance(part,hud.Part):
            if part.name=='line':
                self.settings.hud_position = list(part.position)
            else:
                self.settings.hud_positions[part.name] = list(part.position)
        elif self.canvas.drag_notice is self.speed:
            self.settings.speed_position = list(self.speed.position)
        else:
            self.settings.no_pair_position = list(self.canvas.notice.position)
        self.settings.save(self.config_path)
        self.overlay.update()

    def sound(self, event, level=0):
        if self.settings.sound_enabled and getattr(self.settings, 'sound_'+('auto' if event in ('start','stop') else event)):
            tone = self.settings.combo_tone if event=='combo' else self.settings.pair_tone
            self.sounds.play(event, self.settings.sound_volume, tone, level)

    def edit_settings(self):
        self.pause()
        dialog = QDialog(self)
        dialog.setWindowTitle('麻雀ヘルパーの設定')
        area = self.screen().availableGeometry()
        dialog.resize(min(850,int(area.width()*.92)),min(650,int(area.height()*.88)))
        box = QVBoxLayout(dialog)
        body = QHBoxLayout()
        box.addLayout(body,1)
        nav = QListWidget()
        nav.setAccessibleName('設定カテゴリー')
        nav.setFixedWidth(max(145,nav.fontMetrics().horizontalAdvance('個人プリセット')+40))
        nav.setObjectName('settingsNav')
        nav.setFixedWidth(max(172,nav.fontMetrics().horizontalAdvance('個人プリセット')+68))
        sidebar = QVBoxLayout()
        search = QLineEdit()
        search.setPlaceholderText('設定を検索')
        search.setAccessibleName('設定を検索')
        search.setClearButtonEnabled(True)
        search.setFixedWidth(nav.width())
        sidebar.addWidget(search)
        sidebar.addWidget(nav)
        body.addLayout(sidebar)
        tabs = QTabWidget()
        tabs.setObjectName('settingsPages')
        tabs.tabBar().hide()
        body.addWidget(tabs,1)

        def heading(form,title):
            label = QLabel(title)
            label.setProperty('role','section')
            form.addRow(label)

        def explain(widget,title,description):
            line = QHBoxLayout()
            line.addWidget(widget,1)
            help_button = QPushButton('？')
            help_button.setFixedSize(26,26)
            help_button.setProperty('role','help')
            help_button.setAutoDefault(False)
            help_button.setAccessibleName(title+'の説明')
            help_button.setToolTip(description)
            help_button.clicked.connect(lambda:QMessageBox.information(dialog,title,description))
            line.addWidget(help_button)
            widget.setToolTip(description)
            return line

        def settings_page(title, compact=False):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            page = QWidget()
            if compact:
                column = QVBoxLayout(page)
                layout = QFormLayout()
                column.addLayout(layout)
                column.addStretch(1)
            else:
                layout = QFormLayout(page)
            layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            layout.setVerticalSpacing(9)
            scroll.setWidget(page)
            tabs.addTab(scroll, title)
            return layout

        pairs = settings_page('ペア', compact=True)
        notices = settings_page('案内表示')
        recognition = settings_page('認識・盤面')
        general = settings_page('一般')
        assist = settings_page('認識補助', compact=True)
        planning = settings_page('先読み', compact=True)
        heading(pairs,'オートの操作')
        heading(notices,'ゲーム画面に出すメッセージ')
        heading(general,'アプリの外観')
        app_theme = QComboBox()
        app_theme.setAccessibleName('アプリの配色')
        for value,label in appearance.MODES:
            app_theme.addItem(label,value)
        app_theme.setCurrentIndex(app_theme.findData(self.settings.app_theme))
        general.addRow('配色',explain(app_theme,'アプリの配色','自動ではWindowsのアプリの配色に追従します。ゲーム画像やゲーム上の装飾の色は変わりません。キャンセルすると元の配色に戻ります。'))
        heading(general,'起動時のウィンドウ')
        heading(planning,'次の手を探す')
        heading(assist,'ゲーム画面の取り込み')
        tips = {
            'pair_click_interval':'1組の中で、1枚目をクリックしてから2枚目を押すまでの時間です。2枚目を取りこぼす場合は少し長くします。',
            'batch_pair_interval':'0キーの連続取得で次の組に進むまでの設定時間です。盤面の変化を待つ間は長くなることがあります。',
            'parallel_chain':'次のペアを予約した後、保有マスの変化を待つ間にも別の候補を探します。「次のペアを予約」を有効にすると使えます。',
            'deeper_strategy':'同じ柄が4枚あるときに組み合わせや保有後の展開を比較します。行き詰まりを減らすため、計算量が増えます。',
            'auto_stock':'保有領域の指定と「保有マスへの移動を提案」が必要です。左クリックで保有へ送るゲーム用です。1枚ごとに移動を確認し、通常ペアができれば優先します。最後の1枠は残します。',
            'search_depth':'何手先まで調べるかを指定します。大きくするとより先まで比較できますが、時間制限で探索が終わる場合があります。',
            'search_ms':'1回の探索に使う時間の目安です。長くすると候補を多く比較できますが、表示が遅くなることがあります。',
            'stock_capacity':'ゲーム内で実際に使える保有枠の数です。広告などでロックされた枠を除いてください。',
            'gap_check':'緑色の卓で、半マスずれた牌を見落として端の牌と誤認する場合に試してください。',
            'board_history':'前の盤面から段数を補います。認識方式を固定すると、配置と柄が一致した部分の認識結果を再利用します。',
            'fast_settle':'画面の確認間隔が100ms、安定確認が3フレームの場合に、取得後の待ち時間を短縮します。',
            'early_capture':'安定確認の短縮を有効にし、数字キーの取得結果確認をオフにすると使えます。次の認識に使う画像を先に取得します。',
            'predict_settle':'先行取得が有効なとき、牌が移動し終わる頃に合わせて盤面の確認を始めます。',
            'draft_enabled':'0キーでの取得演出中に次の認識を始めます。先読み、並行照合、演出終了の予測が必要です。盤面が合わなければ仮の結果を破棄します。',
            'check_failure':'クリック後に両方の牌が残っていないか確認します。確認中は次の取得を待つため、連続取得が遅くなります。',
            'threshold':'高いほど見本とよく似た柄だけを採用します。誤ったペアは減りますが、柄が不明になる牌も増えます。',
            'ambiguity_margin':'最も似た見本と次に似た見本の点差です。大きくすると、似た柄の区別がつきにくい牌を保留します。',
            'layer_dx':'同じ位置に重ねた牌が1段上で横に何pxずれるかを指定します。左方向は負、右方向は正です。',
            'layer_dy':'同じ位置に重ねた牌が1段上で縦に何pxずれるかを指定します。上方向は負、下方向は正です。',
            'interval_ms':'小さいほど頻繁に画面を確認します。変化への反応は速くなりますが負荷が増えます。1000msは1秒です。',
            'stable_frames':'安定した画像が何回続けば認識を始めるかを指定します。増やすと演出の途中を拾いにくくなります。',
            'change_threshold':'値が小さいほどわずかな変化にも反応します。演出で繰り返し認識される場合は無視領域の設定も確認してください。',
            'surface_brightness':'牌の表面として扱う明るさの下限です。高すぎると暗い牌を見逃し、低すぎると背景を拾うことがあります。',
        }
        def option(form,key,widget,label=None):
            title = label or widget.text()
            control = explain(widget,title,tips[key]) if key in tips else widget
            if label:
                form.addRow(label,control)
            else:
                form.addRow(control)

        plan_checks = {}
        for key, label in [('lookahead','連鎖先読みを有効にする'), ('reserve_chain','0キーで次のペアを予約し、再認識後に優先'),
                              ('parallel_chain','保有マスの確認中も次のペアを探す（並行照合）'),
                           ('endgame','終盤に認識済みの牌の全消しを探索'), ('show_chain','予測ペアを破線で表示'),
                           ('animate_chain','破線を流れるように動かす'),
                           ('chain_numbers','予測ペアに何手先かを表示（+1、+2、+3）'),
                           ('deeper_strategy','行き詰まりにくい組み合わせを優先する'),
                           ('warn_dead_end','次の手が続かない予測に！を表示'),
                           ('suggest_stock','ペアがないとき保有マスへの移動を提案'),
                           ('auto_stock','オートで「保有1〜3」を順に取得（0キー・オートスイッチ）'),
                           ('plan_debug','クイックデバッグに探索情報を保存')]:
            check = QCheckBox(label)
            check.setChecked(getattr(self.settings,key))
            plan_checks[key] = check
        stats = settings_page('履歴・統計', compact=True)
        profiles = settings_page('ゲーム別設定', compact=True)
        audio = settings_page('お遊び', compact=True)
        from PySide6.QtWidgets import QColorDialog
        from PySide6.QtWidgets import QTabBar
        section = QTabBar()
        section.setObjectName('funTabs')
        section.setDrawBase(False)
        section.setUsesScrollButtons(True)
        section.setElideMode(Qt.ElideNone)
        section.setAccessibleName('お遊びの項目')
        audio.addRow(section)
        sections = []
        audio_scroll = tabs.widget(tabs.count()-1)
        def add_section(title):
            section.addTab(title)
            panel = QWidget()
            layout = QFormLayout(panel)
            layout.setContentsMargins(0,4,0,0)
            layout.setVerticalSpacing(9)
            layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            sections.append(panel)
            audio.addRow(panel)
            return layout
        common = add_section('共通')
        boards = add_section('盤面・履歴')
        music = add_section('音声グラフ')
        meters = add_section('負荷・速度')
        effects = add_section('効果音')
        animations = add_section('演出')
        heading(animations,'ペア取得時の演出')
        target_effect = QCheckBox('狙い撃ち')
        target_effect.setChecked(self.settings.target_effect)
        animations.addRow(target_effect)
        note_effect = QLabel('数字キーやオートで取得するとき、対象の牌に照準が絞り込まれます。クリックのタイミングは変わりません。')
        note_effect.setWordWrap(True)
        animations.addRow(note_effect)
        def select_section(index):
            for i,panel in enumerate(sections):
                panel.setVisible(i==index)
            audio_scroll.verticalScrollBar().setValue(0)
        section.currentChanged.connect(select_section)
        select_section(0)
        heading(common,'グラフとオートボタンの配色')
        heading(music,'音を取得する機器・アプリ')
        heading(meters,'CPU使用率の計測対象')
        heading(effects,'音を鳴らすタイミング')
        designs = {}
        output = QComboBox()
        output.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        for label,value in self.output_options():
            output.addItem(label,value)
        output.setCurrentIndex(output.findData(self.settings.hud_output))
        music.addRow('再生音の取得先',output)
        system_cpu = QCheckBox('CPUの対象をPC全体にする（通常はヘルパー）')
        system_cpu.setChecked(self.settings.hud_system_cpu)
        meters.addRow(explain(system_cpu,'CPU使用率','オフではヘルパー、オンではPC全体の負荷を表示します。RAMはヘルパーの使用量、SCANは直近の認識スレッドの使用率です。'))
        hud_checks = {}
        hud_sizes = {}
        colors = dict(self.settings.hud_colors)
        preview = hud.Dashboard()
        for attr in ('stats','values','rates','axes','suits','known','total','pairs','history','sound'):
            setattr(preview,attr,getattr(self.hud,attr))
        def apply_appearance(candidate):
            candidate.hud_system_cpu = system_cpu.isChecked()
            candidate.hud_designs = {k:v.currentData() for k,v in designs.items()}
            candidate.hud_sizes = {k:v.value() for k,v in hud_sizes.items()}
            candidate.hud_colors = colors.copy()
            candidate.hud_position = panel_position
            candidate.hud_positions = panel_positions
            candidate.hud_opacity = opacity.value()
            candidate.hud_enabled = hud_checks['hud_enabled'].isChecked()
            candidate.hud_auto = hud_checks['hud_auto'].isChecked()
            candidate.hud_charts = [k for k in hud.NAMES if hud_checks[k].isChecked()]
        def refresh_preview():
            draft = copy.copy(preset_base[0])
            apply_appearance(draft)
            preview.stats = copy.deepcopy(self.hud.stats)
            preview.stats.sample(draft.hud_system_cpu)
            preview.configure(draft)
            self.canvas.update()
        def set_swatch(button,name):
            color = colors.get(name,hud.palette(designs[name].currentData(),self.settings.hud_theme)[1])
            button.setStyleSheet(f'background:{color};color:{"black" if QColor(color).lightness()>135 else "white"}')
            button.setText(color.upper())
        def pick_color(button,name):
            color = QColorDialog.getColor(QColor(colors.get(name,hud.palette(designs[name].currentData(),self.settings.hud_theme)[1])),dialog,'表示色')
            if color.isValid():
                colors[name] = color.name()
                update_colors()
        swatches = {}
        def update_colors():
            for key,button in swatches.items():
                set_swatch(button,key)
            refresh_preview()
        def set_all_colors():
            color = QColorDialog.getColor(QColor(colors.get('line',self.hud.primary)),dialog,'全体の主色')
            if color.isValid():
                colors.update(dict.fromkeys(hud.SIZES,color.name()))
                update_colors()
        uniform = QPushButton('全体の主色を選択…')
        uniform.clicked.connect(set_all_colors)
        restore = QPushButton('全体をテーマ色に戻す')
        restore.clicked.connect(lambda:(colors.clear(),update_colors()))
        common.addRow(uniform,restore)
        common.addRow(QLabel('オートを含む全部品に適用します。保存前にプレビューできます。'))
        descriptions = {
            'auto':'表示のオン・オフは「ペア・オート」で変更します。ゲーム上でクリックすると0キー長押しと同じ動作をします。',
            'radar':'柄の判明率、取得可能な割合、ペアに含まれる割合、保有枠の空き、平均照合スコアを表示します。',
            'eta':'消失を推定した直近最大10組のペースから計算します。2組未満では未算出です。隠れている牌は含みません。',
            'heat':'新しい盤面を検知するとリセットします。取得位置を12列×8行で集計します。赤いほど多く、白丸は直近の位置です。',
            'suits':'認識できた萬子・筒子・索子・字牌の枚数です。花牌や不明な柄は含みません。',
            'history':'直近の操作を4件表示します。「送信」はクリックを送った段階で、消去は未確認です。',
            'line':'直近10回の認識時間と、牌の柄を特定できた割合です。正解率とは異なります。',
            'wave':'低音から高音まで24帯域の強さを、円の左右に対称に表示します。',
            'spectrum':'左から低音、高音の順に24帯域の強さを表示します。',
            'cpu':'CPUとメモリ使用量、画像認識の負荷と処理時間を表示します。'
        }
        for name,title in [('hud_enabled','選択したグラフ・履歴をゲーム画面に表示'),('hud_auto','ゲーム上にオートスイッチを表示'),*hud.NAMES.items()]:
            layout = (common if name.startswith('hud_') else music if name in ('wave','spectrum')
                      else meters if name in ('line','cpu') else boards)
            item = QCheckBox(title)
            item.setChecked(getattr(self.settings,name) if name.startswith('hud_') else name in self.settings.hud_charts)
            hud_checks[name] = item
            if name=='hud_auto':
                pairs.addRow(item)
                item.setToolTip('サイズ・色・デザインは「お遊び」で変更できます。')
            if name=='hud_enabled':
                audio.insertRow(1,item)
                continue
            key = 'auto' if name=='hud_auto' else name
            line = QHBoxLayout()
            size_box = appearance.Number()
            size_box.setRange(50,200)
            size_box.setSuffix(' %')
            size_box.setSingleStep(10)
            size_box.setValue(self.settings.hud_sizes.get(key,100))
            hud_sizes[key] = size_box
            button = QPushButton()
            button.setMinimumWidth(90)
            swatches[key] = button
            button.clicked.connect(lambda checked=False,b=button,k=key:pick_color(b,k))
            inherit = QPushButton('テーマ色')
            inherit.clicked.connect(lambda checked=False,k=key:(colors.pop(k,None),update_colors()))
            line.addWidget(size_box)
            line.addWidget(button)
            line.addWidget(inherit)
            title_widget = QLabel('オートスイッチ') if key=='auto' else item
            title_widget.setStyleSheet('font-weight:600; padding-top:4px;')
            from PySide6.QtWidgets import QFrame
            card = QFrame()
            card.setObjectName('appearanceCard')
            layout.addRow(card)
            layout = QFormLayout(card)
            layout.setContentsMargins(12,8,12,10)
            layout.setVerticalSpacing(6)
            layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            layout.addRow(explain(title_widget,title,descriptions[key]))
            style = designs[key] = QComboBox()
            for value,label in hud.designs(key).items():
                style.addItem(label,value)
            style.setCurrentIndex(style.findData(self.settings.hud_designs.get(key,'classic')))
            style.currentIndexChanged.connect(update_colors)
            layout.addRow('デザイン',style)
            layout.addRow('倍率・主色',line)
        explanation = QLabel('YouTube はブラウザー（chrome.exe、msedge.exe など）を選択。別タブの音も含みます。機器を選ぶとその出力全体を表示します。音声は保存しません。')
        explanation.setWordWrap(True)
        music.insertRow(2,explanation)
        opacity = appearance.Number()
        opacity.setRange(0,100)
        opacity.setSuffix(' %')
        opacity.setValue(self.settings.hud_opacity)
        common.insertRow(3,'グラフ背景の不透明度',opacity)
        panel_positions = copy.deepcopy(self.settings.hud_positions)
        hint = QLabel('ドラッグは1px刻み。Altで自由移動、Shiftで縦横固定、Ctrlで近くの部品に揃えます。')
        hint.setWordWrap(True)
        common.addRow(hint)
        performance = settings_page('パフォーマンス', compact=True)
        heading(performance,'認識にかかった時間を表示する場所')
        sound_checks = {}
        for key,label in [('sound_enabled','効果音を有効にする'),('sound_auto','0キーの開始・終了'),
                          ('sound_pair','ペアのクリック送信完了'),
                          ('rising_pitch','オート中は取得音の音程を上げる（最大1オクターブ）'),
                          ('sound_combo','連続オート取得でボーナス音を鳴らす'),('sound_failure','取得失敗判定（確認機能使用時）')]:
            check = QCheckBox(label)
            check.setChecked(getattr(self.settings,key))
            sound_checks[key] = check
            effects.addRow(check)
        tones = {}
        heading(effects,'音の種類・音量')
        for key,label in [('pair_tone','通常の取得音'),('combo_tone','ボーナス音')]:
            tone = QComboBox()
            for code,name in TONES.items():
                tone.addItem(name,code)
            tone.setCurrentIndex(tone.findData(getattr(self.settings,key)))
            tones[key] = tone
            effects.addRow(label,tone)
        if self.sounds.error:
            effects.addRow(QLabel('音声機能を読み込めませんでした'))
        capture_mode = QComboBox()
        for label,code in [('自動（推奨）','auto'),('PrintWindow（従来方式）','printwindow'),
                           ('WGC（常時取得）','wgc')]:
            capture_mode.addItem(label,code)
        capture_mode.setCurrentIndex(capture_mode.findData(self.settings.capture_mode))
        assist.addRow('画面取得方式',explain(capture_mode,'画面取得方式','通常は自動を選びます。WGCはゲーム画面を継続的に取得します。画像の不一致が続く場合は従来方式のPrintWindowで確認してください。'))
        wgc_test = QPushButton('WGCの互換性テスト')
        def test_stream():
            hwnd = self.hwnd or self.windows.currentData()
            if not hwnd:
                QMessageBox.information(dialog,'WGC','対象を選択してください。')
                return
            probe = AdaptiveCapture()
            try:
                probe.ignored = self.settings.ignored_regions
                score,count = probe.compare_wgc(hwnd,[field.value() for field in roi_fields])
                message = f'最低一致率 {score:.3%}（3回）　受信 {count}フレーム'
            except Exception as exc:
                message = f'WGCを利用できません。{exc}'
            finally:
                probe.close()
            QMessageBox.information(dialog,'WGCの互換性テスト',message)
        wgc_test.clicked.connect(test_stream)
        assist.addRow(wgc_test)
        assist_checks = {}
        for key, label in [
            ('lock_method','認識方式と牌サイズを固定（盤面が大きく変わると再推定）'),
            ('gap_check', '半マスずれた未検出牌を隣接判定に使う（緑の卓）'),
            ('board_history', '前の盤面から段数を補い、認識結果を再利用する'),
            ('parallel_masks', '大きな盤面の輪郭と差分を複数コアで処理'),
            ('early_capture', '0キー取得後の盤面を先行取得'),
            ('predict_settle', '取得演出の終了時刻を予測して確認開始を調整'),
            ('draft_enabled','0キー中に仮認識を始める（次の盤面を先に解析）'),
            ('draft_throttle','仮認識の破棄が続くと一時的に抑制する'),
            ('fast_settle', '0キー取得直後の安定確認を短縮（100 ms・3フレーム設定時）'),
            ('differential', '差分認識（変化した範囲の輪郭を再検出）'),
            ('auto_recover','0キーで両牌が残った組を除外し別のペアへ進む'),
            ('check_failure', '(非推奨) 数字キーで取得後に結果を確認する'),
            ('exclude_failure', '失敗した組み合わせを盤面が変わるまで除外する'),
            ('save_failure', '失敗時に盤面画像と判定結果を debug/failures に保存する')]:
            check = QCheckBox(label)
            check.setChecked(getattr(self.settings, key))
            assist_checks[key] = check
            if key in ('lock_method','parallel_masks','auto_recover'):
                heading(assist,{'lock_method':'牌の位置と段数','parallel_masks':'処理の高速化','auto_recover':'取り逃したときの処理'}[key])
            option(assist,key,check)
        speed_checks = {}
        panel_position = list(self.settings.hud_position)
        for key, label in [('speed_main', 'メインウィンドウに認識時間を表示'),
                           ('speed_mini', '小窓に表示'), ('speed_game', 'ゲーム画面に表示'),
                           ('speed_details', '処理時間の内訳を表示・記録')]:
            check = QCheckBox(label)
            check.setChecked(getattr(self.settings, key))
            speed_checks[key] = check
            performance.addRow(check)
        corner = QComboBox()
        corner.addItems(['左上', '右上', '左下', '右下'])
        corner.setCurrentText(self.settings.speed_corner)
        if self.settings.speed_position:
            corner.addItem('ドラッグ位置')
            corner.setCurrentText('ドラッグ位置')
        performance.addRow('ゲーム画面の表示位置', corner)
        size = appearance.Number()
        size.setRange(8, 48)
        size.setValue(self.settings.speed_font_size)
        size.setSuffix(' px')
        performance.addRow('小窓・ゲーム画面の文字サイズ', size)
        performance.addRow(QLabel('ゲーム画面の表示位置はプレビュー上でドラッグできます。'))
        general.addRow('アプリのバージョン', QLabel(__version__))
        fields = {}
        specs = [('combo_every','ボーナス音の間隔（組ごと）',1,99,0),('sound_volume','音量（%）',0,100,0),
                 ('pair_count', '同時表示するペア数（組）', 1, 99, 0),
                 ('pair_click_interval', '1枚目から2枚目までの間隔（秒）', 0, 10, 2),
                 ('batch_pair_interval', '次のペアまでの間隔（秒）', 0, 60, 2),
                 ('preview_steps','破線で表示する手数（手）',1,3,0),
                 ('dash_speed','破線の速度（px/秒）',10,150,0),
                 ('chain_opacity','破線の不透明度（%）',10,100,0),
                 ('stock_capacity','使用できる保有マスの総数',1,20,0),
                 ('search_depth','何手先まで調べるか（手）',1,8,0),
                 ('endgame_tiles','終盤探索を始める残り枚数',2,40,0),
                 ('search_ms','探索の制限時間（ms）',1,100,0),
                 ('failure_wait', '取得後の確認待ち（秒）', .1, 10, 2),
                 ('failure_limit', '除外までの失敗回数', 1, 10, 0),
                 ('initial_width', '起動時の幅（px）', 760, 16384, 0),
                 ('initial_height', '起動時の高さ（px）', 360, 16384, 0),
                 ('tile_width', '牌の表面の幅', 8, 4000, 2),
                 ('tile_height', '牌の表面の高さ', 8, 4000, 2),
                 ('layer_dx', '1段上がるときの横のずれ', -1000, 1000, 2),
                 ('layer_dy', '1段上がるときの縦のずれ', -1000, 1000, 2),
                 ('threshold', '柄を採用する最低一致度', 0, 1, 3),
                 ('ambiguity_margin', '柄の候補1位と2位に必要な点差', 0, 1, 3),
                 ('interval_ms', '画面の確認間隔（ms）', 100, 60000, 0),
                 ('stable_frames', '安定を確認するフレーム数', 2, 100, 0),
                 ('change_threshold', '画面の変化を許容する平均差', 0, 255, 2),
                 ('surface_brightness', '牌の表面の明るさの下限', 0, 255, 0)]
        for key, label, low, high, decimals in specs:
            if key in ('tile_width','threshold','interval_ms'):
                heading(recognition,{'tile_width':'牌のサイズと段差（px）','threshold':'見本との柄合わせ','interval_ms':'画面の変化と安定の判定'}[key])
            field = appearance.Decimal() if decimals else appearance.Number()
            field.setRange(low, high)
            if decimals:
                field.setDecimals(decimals)
                field.setSingleStep(.01 if high == 1 or key in ('pair_click_interval', 'batch_pair_interval') else 1)
            field.setValue(getattr(self.settings, key))
            fields[key] = field
            target = recognition
            if key in ('sound_volume','combo_every'):
                target = effects
            elif key in ('pair_count', 'pair_click_interval', 'batch_pair_interval'):
                target = pairs
            elif key in ('search_depth','endgame_tiles','search_ms','preview_steps','dash_speed','chain_opacity','stock_capacity'):
                target = planning
            elif key in ('failure_wait', 'failure_limit'):
                target = assist
                if decimals:
                    field.setSingleStep(.1)
            elif key in ('initial_width', 'initial_height'):
                target = general
            if target is not planning:
                option(target,key,field,label)
        for title,keys in [
            ('',('lookahead','reserve_chain','parallel_chain','deeper_strategy','search_depth','search_ms')),
            ('終盤の全消し',('endgame','endgame_tiles')),
            ('予測ペアの表示',('show_chain','preview_steps','chain_opacity','animate_chain','dash_speed','chain_numbers','warn_dead_end')),
            ('保有マス',('suggest_stock','stock_capacity','auto_stock','plan_debug'))]:
            if title:
                heading(planning,title)
            for key in keys:
                if key in plan_checks:
                    option(planning,key,plan_checks[key])
                else:
                    option(planning,key,fields[key],next(row[1] for row in specs if row[0]==key))
        def preview_audio(key):
            volume = fields['sound_volume'].value()
            tone = tones['combo_tone' if key=='combo' else 'pair_tone'].currentData()
            self.sounds.play(key,volume,tone)
            if key=='pair' and sound_checks['rising_pitch'].isChecked():
                for level in range(1,5):
                    QTimer.singleShot(160*level,dialog,lambda n=level:self.sounds.play('pair',volume,tone,n))
        heading(effects,'試聴')
        for event,label in [('pair','取得音'),('combo','ボーナス音'),('start','開始'),('stop','終了'),('failure','失敗')]:
            play = QPushButton(label+'を試聴')
            play.clicked.connect(lambda checked=False, key=event: preview_audio(key))
            effects.addRow(play)
        adaptive = QCheckBox('0キーの取得間隔を自動調整（独立ペアを高速化）')
        adaptive.setChecked(self.settings.adaptive_batch)
        pairs.addRow(explain(adaptive,'取得間隔の自動調整','前のペアを取っても位置や取得可否に影響しないペアは、設定した間隔より早く取得することがあります。'))
        hint = QLabel('保有マスの利用には「領域設定」で保有領域を指定してください。')
        hint.setWordWrap(True)
        planning.addRow(hint)
        planning.addRow(QLabel('優先順位は「ペア・オート」で変更できます。隠れた牌の柄は予測しません。'))
        def toggle_plan():
            enabled = plan_checks['lookahead'].isChecked()
            for name, widget in plan_checks.items():
                if name != 'lookahead':
                    widget.setEnabled(enabled)
            fields['search_depth'].setEnabled(enabled)
            fields['search_ms'].setEnabled(enabled)
            plan_checks['parallel_chain'].setEnabled(enabled and plan_checks['reserve_chain'].isChecked())
            fields['endgame_tiles'].setEnabled(enabled and plan_checks['endgame'].isChecked())
            display = enabled and plan_checks['show_chain'].isChecked()
            for name in ('animate_chain','chain_numbers'):
                plan_checks[name].setEnabled(display)
            for name in ('preview_steps','chain_opacity'):
                fields[name].setEnabled(display)
            fields['dash_speed'].setEnabled(display and plan_checks['animate_chain'].isChecked())
            plan_checks['auto_stock'].setEnabled(enabled and plan_checks['suggest_stock'].isChecked())
            fields['stock_capacity'].setEnabled(enabled and plan_checks['suggest_stock'].isChecked())
        for check in plan_checks.values():
            check.toggled.connect(toggle_plan)
        toggle_plan()
        def toggle_capture():
            enabled = assist_checks['fast_settle'].isChecked() and not assist_checks['check_failure'].isChecked()
            assist_checks['early_capture'].setEnabled(enabled)
            assist_checks['predict_settle'].setEnabled(enabled and assist_checks['early_capture'].isChecked())
        for key in ('fast_settle','check_failure','early_capture'):
            assist_checks[key].toggled.connect(toggle_capture)
        toggle_capture()
        assist_checks['draft_enabled'].toggled.connect(assist_checks['draft_throttle'].setEnabled)
        assist_checks['draft_throttle'].setEnabled(assist_checks['draft_enabled'].isChecked())
        master = assist_checks['check_failure']
        for widget in (assist_checks['exclude_failure'], assist_checks['save_failure'],
                       fields['failure_wait'], fields['failure_limit']):
            widget.setEnabled(master.isChecked())
            master.toggled.connect(widget.setEnabled)
        assist.addRow(QLabel('取得結果の確認中は、次の自動取得を待ちます。'))
        notice_text = QLineEdit(self.settings.no_pair_text)
        notices.addRow('ペアがないときの表示文', notice_text)
        idle_text = QLineEdit(self.settings.idle_text)
        notices.addRow('待機中の表示文', idle_text)
        found_text = QLineEdit(self.settings.found_pairs_text)
        notices.addRow('ペア発見時の表示文（{件数}）', found_text)
        recognizing = QLineEdit(self.settings.recognizing_text)
        searching = QLineEdit(self.settings.searching_text)
        font_size = appearance.Number()
        font_size.setRange(8, 96)
        font_size.setSuffix(' px')
        font_size.setValue(self.settings.notice_font_size)
        notices.addRow('画像認識中の表示文', recognizing)
        notices.addRow('ペア検索中の表示文', searching)
        notices.addRow('案内の文字サイズ', font_size)
        heading(notices,'ゲーム画面の牌とペア線')
        show_free = QCheckBox('取れる牌に黄緑の枠を表示')
        show_free.setChecked(self.settings.show_free_on_main)
        notices.addRow(show_free)
        show_blocked = QCheckBox('取れない牌に黄色の枠を表示')
        show_blocked.setChecked(self.settings.show_blocked_on_main)
        notices.addRow(show_blocked)
        grayscale = QCheckBox('黄色の枠の代わりに取れない牌を灰色にする')
        grayscale.setChecked(self.settings.grayscale_blocked)
        grayscale.setEnabled(show_blocked.isChecked())
        show_blocked.toggled.connect(grayscale.setEnabled)
        notices.addRow(grayscale)
        trace = QCheckBox('0キーの自動取得時にペアの枠と線を0.15秒残す')
        trace.setChecked(self.settings.auto_pair_trace)
        notices.addRow(trace)
        disjoint = QCheckBox('1枚の牌を複数のペアに使わない')
        disjoint.setChecked(self.settings.disjoint_pairs)
        pairs.addRow(disjoint)
        priorities = PriorityList(effective_pair_ranks(self.settings))
        pairs.addRow(QLabel('優先順位（上から順に適用・ドラッグで並べ替え）'))
        pairs.addRow(priorities)
        moves = QHBoxLayout()
        for label, delta in [('上へ', -1), ('下へ', 1)]:
            button = QPushButton(label)
            button.setAutoDefault(False)
            button.clicked.connect(lambda checked=False, step=delta: priorities.move_current(step))
            moves.addWidget(button)
        moves.addStretch()
        pairs.addRow(moves)
        mini = QCheckBox('「常に表示」ボタンを表示（取得可否の小窓）')
        mini.setChecked(self.settings.mini_window_enabled)
        general.addRow(mini)
        remember = QCheckBox('次回は終了時のウィンドウサイズを使う')
        remember.setChecked(self.settings.remember_size)
        general.addRow(remember)
        heading(general,'デバッグと検証用データ')
        debug_mode = QCheckBox('デバッグモード')
        debug_mode.setChecked(self.settings.debug_mode)
        general.addRow(explain(debug_mode,'デバッグモード','オンにするとクイックデバッグ、精度検証、画像の記録設定が表示されます。画像の自動収集は別に有効にしてください。'))
        history = QCheckBox('クイックデバッグで直近10秒の画像を最大24枚保存')
        history.setChecked(self.settings.timeline_debug)
        history.setVisible(debug_mode.isChecked())
        debug_mode.toggled.connect(history.setVisible)
        general.addRow(history)
        collect = QCheckBox('誤認識の候補を自動収集（未確認の盤面をローカル保存）')
        collect.setChecked(self.settings.collect_cases)
        general.addRow(collect)
        limit = appearance.Number()
        limit.setRange(1,4096)
        limit.setSuffix(' MB')
        limit.setValue(self.settings.case_limit_mb)
        general.addRow('自動収集の容量上限',limit)
        record_success = QCheckBox('取得成功候補を記録（数字キー操作の前後の画像と判定理由）')
        record_success.setChecked(self.settings.collect_success)
        general.addRow(record_success)
        success_limit = appearance.Number()
        success_limit.setRange(1,4096)
        success_limit.setSuffix(' MB')
        success_limit.setValue(self.settings.success_limit_mb)
        general.addRow('取得成功記録の容量上限',success_limit)
        for widget in (collect,limit,general.labelForField(limit),record_success,
                       success_limit,general.labelForField(success_limit)):
            widget.setVisible(debug_mode.isChecked())
            debug_mode.toggled.connect(widget.setVisible)
        tuning_backup = dict(self.settings.tuning_backup)
        scores = QPushButton('精度検証')
        scores.setAutoDefault(False)
        scores.setVisible(debug_mode.isChecked())
        debug_mode.toggled.connect(scores.setVisible)

        def open_scores():
            from .score_dialog import ScoreDialog
            from .improve import PARAMS
            config = copy.deepcopy(self.settings)
            for key in PARAMS:
                setattr(config,key,fields[key].value())
            config.tuning_backup = dict(tuning_backup)
            panel = ScoreDialog(dialog, self.debug_directory(), self.base, config)
            panel.exec()
            if panel.chosen:
                tuning_backup.clear()
                tuning_backup.update({k:fields[k].value() for k in PARAMS})
                for key in PARAMS:
                    fields[key].setValue(panel.chosen[key])
            panel.deleteLater()

        scores.clicked.connect(open_scores)
        general.addRow(scores)
        heading(recognition,'ゲームごとの判定ルール')
        flat = QCheckBox('牌が重ならないゲームだけで有効にする')
        flat.setChecked(self.settings.flat_board)
        recognition.addRow('単層の描画規則', flat)
        auto_pairs = QCheckBox('画像から取れる牌とペアを自動判定する')
        auto_pairs.setChecked(self.settings.auto_pairs)
        recognition.addRow('ペアの自動認識', auto_pairs)
        learn = QCheckBox('一致した未知の柄を見本として保存')
        learn.setChecked(self.settings.auto_register)
        recognition.addRow('柄の自動登録', learn)
        shade = QCheckBox('この盤面の明るい牌面を空き判定に使用')
        shade.setChecked(self.settings.use_bright_face_cue)
        recognition.addRow('テーマ固有の色判定', shade)
        roi_fields = []
        recognition.addRow(QLabel('盤面範囲（対象ウィンドウに対する比率 0〜1）'))
        for label, value in zip(('左', '上', '幅', '高さ'), self.settings.roi):
            field = appearance.Decimal()
            field.setRange(0, 1)
            field.setDecimals(6)
            field.setSingleStep(.01)
            field.setValue(value)
            roi_fields.append(field)
            recognition.addRow(label, field)
        action_row = QHBoxLayout()
        recognition.addRow(action_row)
        self.button(action_row, '登録した見本の一覧・編集', self.manage_templates)
        from .paths import display_path
        path = QLineEdit(display_path(self.config_path))
        path.setReadOnly(True)
        path.setToolTip('アプリのフォルダを基準にした保存先です。別ドライブの場合はフルパスで表示します。')
        general.addRow('設定の保存先', path)
        summary = QLabel(self.session.summary())
        heading(stats,'今回のプレイ記録')
        stats.addRow(summary)
        history_list = QListWidget()
        history_list.addItems(list(self.session.events))
        stats.addRow(history_list)
        def clear_stats():
            self.session = Session()
            self.last_auto_meter = None
            self.auto_report.hide()
            summary.setText(self.session.summary())
            history_list.clear()
        clear_button = QPushButton('統計と履歴をクリア')
        clear_button.clicked.connect(clear_stats)
        stats.addRow(clear_button)

        preset_base = [self.settings]
        def read_controls():
            candidate = copy.deepcopy(preset_base[0])
            candidate.app_theme = app_theme.currentData()
            for key, field in fields.items():
                setattr(candidate, key, field.value())
            for name,tone in tones.items():
                setattr(candidate,name,tone.currentData())
            candidate.capture_mode = capture_mode.currentData()
            candidate.adaptive_batch = adaptive.isChecked()
            for name, check in {**sound_checks, **speed_checks, **assist_checks, **plan_checks}.items():
                setattr(candidate, name, check.isChecked())
            if corner.currentText() != 'ドラッグ位置':
                candidate.speed_position = []
                candidate.speed_corner = corner.currentText()
            candidate.hud_output = output.currentData()
            apply_appearance(candidate)
            candidate.speed_font_size = size.value()
            candidate.idle_text = idle_text.text().strip()
            candidate.found_pairs_text = found_text.text().strip()
            candidate.recognizing_text = recognizing.text().strip()
            candidate.searching_text = searching.text().strip()
            candidate.notice_font_size = font_size.value()
            candidate.no_pair_text = notice_text.text().strip()
            candidate.disjoint_pairs = disjoint.isChecked()
            candidate.pair_ranks = priorities.ranks()
            candidate.show_blocked_on_main = show_blocked.isChecked()
            candidate.auto_pair_trace = trace.isChecked()
            candidate.target_effect = target_effect.isChecked()
            candidate.grayscale_blocked = grayscale.isChecked()
            candidate.show_free_on_main = show_free.isChecked()
            candidate.mini_window_enabled = mini.isChecked()
            candidate.debug_mode = debug_mode.isChecked()
            candidate.timeline_debug = history.isChecked()
            candidate.collect_cases = collect.isChecked()
            candidate.case_limit_mb = limit.value()
            candidate.collect_success = record_success.isChecked()
            candidate.success_limit_mb = success_limit.value()
            candidate.tuning_backup = tuning_backup
            candidate.remember_size = remember.isChecked()
            candidate.flat_board = flat.isChecked()
            candidate.auto_pairs = auto_pairs.isChecked()
            candidate.auto_register = learn.isChecked()
            candidate.use_bright_face_cue = shade.isChecked()
            candidate.roi = [f.value() for f in roi_fields]
            return candidate

        presets = settings_page('個人プリセット', compact=True)

        preset_file = self.config_path.parent/'user-presets.json'
        try:
            preset_store = json.loads(preset_file.read_text(encoding='utf8')) if preset_file.exists() else {}
            if not isinstance(preset_store,dict) or not all(isinstance(v,dict) for v in preset_store.values()):
                raise ValueError()
        except (ValueError,OSError):
            preset_store = None
        excluded = {'templates','window_title','roi','ignored_regions','stock_regions',
                    'imported_bundle_entries','last_size','tuning_backup'}
        preset_names = QComboBox()
        preset_names.addItems(sorted(preset_store or {}))
        heading(presets,'登録牌・対象・領域を維持して切り替える')
        presets.addRow('保存済み',preset_names)
        help_text = QLabel('編集中の設定を名前付きで記録します。登録牌・対象・盤面領域は維持します。読み込み後は「保存」で適用します。')
        if preset_store is None:
            help_text.setText('個人プリセットを読み込めません。user-presets.json を確認してください。')
        help_text.setWordWrap(True)
        presets.addRow(help_text)

        def change_preset(mode):
            name = preset_names.currentText()
            if mode=='new':
                name,ok = QInputDialog.getText(dialog,'個人プリセット','名前')
                name = name.strip()
                if not ok:
                    return
                if not name or len(name)>50 or name in preset_store:
                    raise ValueError('重複しない名前を1〜50文字で指定してください。')
            elif not name:
                return
            elif QMessageBox.question(dialog,'個人プリセット',f'「{name}」を{mode}しますか？')!=QMessageBox.StandardButton.Yes:
                return
            updated = preset_store.copy()
            if mode=='削除':
                del updated[name]
            else:
                config = read_controls()
                config.validate()
                updated[name] = {k:v for k,v in vars(config).items() if k not in excluded}
            temporary = preset_file.with_suffix('.tmp')
            temporary.write_text(json.dumps(updated,ensure_ascii=False,indent=2),encoding='utf8')
            temporary.replace(preset_file)
            preset_store.clear()
            preset_store.update(updated)
            preset_names.clear()
            preset_names.addItems(sorted(updated))
            preset_names.setCurrentText(name)
            help_text.setText('プリセット一覧を更新しました。登録・上書き・削除は即時反映されます。')

        def load_preset():
            name = preset_names.currentText()
            if not name:
                return
            cfg = copy.deepcopy(self.settings)
            for k,v in preset_store[name].items():
                if k in vars(cfg) and k not in excluded:
                    setattr(cfg,k,copy.deepcopy(v))
            cfg.validate()
            preset_base[0] = cfg
            app_theme.setCurrentIndex(app_theme.findData(cfg.app_theme))
            for k,widget in fields.items():
                widget.setValue(getattr(cfg,k))
            for k,widget in {**tones,'capture_mode':capture_mode}.items():
                widget.setCurrentIndex(widget.findData(getattr(cfg,k)))
            for k,widget in {**sound_checks,**speed_checks,**assist_checks,**plan_checks}.items():
                widget.setChecked(getattr(cfg,k))
            for widget,k in ((adaptive,'adaptive_batch'),(disjoint,'disjoint_pairs'),(show_blocked,'show_blocked_on_main'),
                    (target_effect,'target_effect'),(trace,'auto_pair_trace'),(grayscale,'grayscale_blocked'),(show_free,'show_free_on_main'),
                    (mini,'mini_window_enabled'),(debug_mode,'debug_mode'),(history,'timeline_debug'),
                    (collect,'collect_cases'),(record_success,'collect_success'),(remember,'remember_size'),
                    (flat,'flat_board'),(auto_pairs,'auto_pairs'),(learn,'auto_register'),(shade,'use_bright_face_cue'),
                    (system_cpu,'hud_system_cpu')):
                widget.setChecked(getattr(cfg,k))
            for widget,k in ((size,'speed_font_size'),(font_size,'notice_font_size'),(limit,'case_limit_mb'),
                             (success_limit,'success_limit_mb'),(opacity,'hud_opacity')):
                widget.setValue(getattr(cfg,k))
            for widget,k in ((idle_text,'idle_text'),(found_text,'found_pairs_text'),(recognizing,'recognizing_text'),
                             (searching,'searching_text'),(notice_text,'no_pair_text')):
                widget.setText(getattr(cfg,k))
            if cfg.speed_position and corner.findText('ドラッグ位置')<0:
                corner.addItem('ドラッグ位置')
            corner.setCurrentText('ドラッグ位置' if cfg.speed_position else cfg.speed_corner)
            priorities.load_ranks(effective_pair_ranks(cfg))
            if output.findData(cfg.hud_output)<0:
                output.addItem('未接続　'+cfg.hud_output,cfg.hud_output)
            output.setCurrentIndex(output.findData(cfg.hud_output))
            panel_position[:] = cfg.hud_position
            panel_positions.update(copy.deepcopy(cfg.hud_positions))
            colors.clear()
            colors.update(cfg.hud_colors)
            for k,box in hud_checks.items():
                box.setChecked(getattr(cfg,k) if k.startswith('hud_') else k in cfg.hud_charts)
            for k,box in designs.items():
                box.setCurrentIndex(box.findData(cfg.hud_designs.get(k,'classic')))
                hud_sizes[k].setValue(cfg.hud_sizes.get(k,100))
            update_colors()
            help_text.setText(f'「{name}」をプレビュー中。保存で適用、キャンセルで元に戻ります。')

        for label,action in [('編集中の設定を新規登録',lambda:change_preset('new')),('読み込んでプレビュー',load_preset),
                             ('上書き',lambda:change_preset('上書き')),('削除',lambda:change_preset('削除'))]:
            button = QPushButton(label)
            button.clicked.connect(lambda checked=False,fn=action:self.safe(fn))
            button.setEnabled(preset_store is not None)
            presets.addRow(button)
        folder = self.base / 'profiles'
        choices = QComboBox()
        def refresh_profiles():
            choices.clear()
            choices.addItems(sorted(p.stem for p in folder.glob('*.json')))
        refresh_profiles()
        heading(profiles,'登録牌・対象・領域を含めて切り替える')
        profiles.addRow('保存済み',choices)
        note = QLabel('保存済みの設定を名前を付けて記録します。この画面で編集中の変更は先に保存してください。切替後は対象を再取得してください。')
        note.setWordWrap(True)
        profiles.addRow(note)
        selected_profile = []
        def store_profile():
            name,ok = QInputDialog.getText(dialog,'ゲーム別設定','新しい名前')
            if not ok:
                return
            import re
            name = name.strip()
            if not re.fullmatch(r'[\wー -]{1,60}',name) or Path(name+'.json').is_reserved():
                note.setText('名前には文字、数字、空白、ハイフン、下線を使用できます。')
                return
            from dataclasses import asdict
            try:
                folder.mkdir(exist_ok=True)
                with (folder/(name+'.json')).open('x',encoding='utf8') as f:
                    json.dump(asdict(self.settings),f,ensure_ascii=False,indent=2)
            except FileExistsError:
                note.setText('同名の設定があります。別の名前で保存してください。')
                return
            refresh_profiles()
            choices.setCurrentText(name)
            note.setText('保存しました。')
        def switch_profile():
            if choices.currentIndex()<0:
                return
            name = choices.currentText()
            profile = Settings.load(folder/(name+'.json'))
            Recognizer(profile,self.base)
            if QMessageBox.question(dialog,'ゲーム別設定',f'「{name}」に切り替えますか？ 現在の設定と編集中の変更は置き換わります。') == QMessageBox.StandardButton.Yes:
                selected_profile.append(profile)
                dialog.accept()
        for label,callback in [('現在の設定を新規保存',store_profile),('選択した設定に切り替える',switch_profile)]:
            button = QPushButton(label)
            button.clicked.connect(lambda checked=False, action=callback:self.safe(action))
            profiles.addRow(button)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        defaults = Settings()

        def reset_current_tab():
            page = tabs.currentWidget().widget()
            for key, field in fields.items():
                if page.isAncestorOf(field):
                    field.setValue(getattr(defaults, key))
            if page is pairs.parentWidget():
                hud_checks['hud_auto'].setChecked(False)
                priorities.load_ranks(effective_pair_ranks(defaults))
                adaptive.setChecked(defaults.adaptive_batch)
                disjoint.setChecked(defaults.disjoint_pairs)
            elif page is audio.parentWidget():
                target_effect.setChecked(False)
                system_cpu.setChecked(False)
                output.setCurrentIndex(0)
                panel_position[:] = defaults.hud_position
                for key in designs:
                    if key!='line':
                        panel_positions[key] = defaults.hud_positions[key]
                    hud_sizes[key].setValue(100)
                    colors.pop(key,None)
                    designs[key].setCurrentIndex(0)
                update_colors()
                opacity.setValue(defaults.hud_opacity)
                for name,check in hud_checks.items():
                    if name=="hud_auto":
                        continue
                    check.setChecked(getattr(defaults,name) if name.startswith('hud_') else name in defaults.hud_charts)
                for name, tone in tones.items():
                    tone.setCurrentIndex(tone.findData(getattr(defaults,name)))
                for name, check in sound_checks.items():
                    check.setChecked(getattr(defaults, name))
            elif page is notices.parentWidget():
                notice_text.setText(defaults.no_pair_text)
                idle_text.setText(defaults.idle_text)
                found_text.setText(defaults.found_pairs_text)
                recognizing.setText(defaults.recognizing_text)
                searching.setText(defaults.searching_text)
                font_size.setValue(defaults.notice_font_size)
                show_free.setChecked(defaults.show_free_on_main)
                show_blocked.setChecked(defaults.show_blocked_on_main)
                grayscale.setChecked(defaults.grayscale_blocked)
                trace.setChecked(defaults.auto_pair_trace)
            elif page is recognition.parentWidget():
                flat.setChecked(defaults.flat_board)
                auto_pairs.setChecked(defaults.auto_pairs)
                learn.setChecked(defaults.auto_register)
                shade.setChecked(defaults.use_bright_face_cue)
                for field, value in zip(roi_fields, defaults.roi):
                    field.setValue(value)
            elif page is planning.parentWidget():
                for name, check in plan_checks.items():
                    check.setChecked(getattr(defaults, name))
            elif page is assist.parentWidget():
                capture_mode.setCurrentIndex(capture_mode.findData(defaults.capture_mode))
                for name, check in assist_checks.items():
                    check.setChecked(getattr(defaults, name))
            elif page is performance.parentWidget():
                for name, check in speed_checks.items():
                    check.setChecked(getattr(defaults, name))
                corner.setCurrentText(defaults.speed_corner)
                size.setValue(defaults.speed_font_size)
            elif page is general.parentWidget():
                app_theme.setCurrentIndex(app_theme.findData(defaults.app_theme))
                mini.setChecked(defaults.mini_window_enabled)
                debug_mode.setChecked(defaults.debug_mode)
                history.setChecked(defaults.timeline_debug)
                collect.setChecked(defaults.collect_cases)
                limit.setValue(defaults.case_limit_mb)
                record_success.setChecked(defaults.collect_success)
                success_limit.setValue(defaults.success_limit_mb)
                remember.setChecked(defaults.remember_size)

        tabs.tabBar().moveTab(tabs.count()-1,1)
        categories = ['ペア','先読み','案内表示','お遊び','認識・盤面','認識補助','パフォーマンス',
                      '一般','個人プリセット','ゲーム別設定','履歴・統計']
        display_names = {'一般':'一般・デバッグ','パフォーマンス':'認識時間の表示','ペア':'ペア・オート'}
        for title in categories:
            index = next(i for i in range(tabs.count()) if tabs.tabText(i)==title)
            item = QListWidgetItem(display_names.get(title,title))
            item.setData(Qt.ItemDataRole.UserRole,index)
            nav.addItem(item)
        nav.currentItemChanged.connect(lambda item,_:tabs.setCurrentIndex(item.data(Qt.ItemDataRole.UserRole)) if item else None)
        from PySide6.QtWidgets import QCompleter
        targets = {}
        for row in range(nav.count()):
            entry=nav.item(row)
            scroll=tabs.widget(entry.data(Qt.ItemDataRole.UserRole))
            page=scroll.widget()
            targets[entry.text()] = (row,None,None)
            for control in page.findChildren(QWidget):
                if not isinstance(control,(QCheckBox,QLabel,QPushButton)):
                    continue
                caption=control.text().strip()
                if not caption or len(caption)>55 or caption.startswith('<') or caption.startswith('#') or caption=='？':
                    continue
                sub=next((i for i,panel in enumerate(sections) if panel.isAncestorOf(control)),None)
                group=section.tabText(sub) if sub is not None else entry.text()
                targets.setdefault(group+'  /  '+caption,(row,sub,control))
        def jump_to(label):
            if label not in targets:
                return
            row,sub,control=targets[label]
            nav.setCurrentRow(row)
            if sub is not None:
                section.setCurrentIndex(sub)
            search.clear()
            if control is not None:
                dest=tabs.currentWidget()
                QTimer.singleShot(0,dialog,lambda:dest.ensureWidgetVisible(control,10,55))
        matches = QCompleter(list(targets),search)
        matches.setFilterMode(Qt.MatchContains)
        matches.setCaseSensitivity(Qt.CaseInsensitive)
        search.setCompleter(matches)
        matches.activated[str].connect(jump_to)
        for i in range(section.count()):
            targets[section.tabText(i)] = (categories.index('お遊び'),i,None)
        self.appearance.navigation(nav)
        nav.setCurrentRow(0)
        reset = buttons.addButton('この分類を初期値に戻す', QDialogButtonBox.ButtonRole.ResetRole)
        reset.setProperty('role','reset')
        buttons.button(QDialogButtonBox.StandardButton.Save).setProperty('role','primary')
        reset.clicked.connect(reset_current_tab)
        tabs.currentChanged.connect(lambda i:reset.setText('お遊び全体を初期値に戻す' if tabs.widget(i)==audio_scroll else 'この分類を初期値に戻す'))
        tabs.currentChanged.connect(lambda index: reset.setEnabled(tabs.widget(index).widget() not in
                                     (profiles.parentWidget(),stats.parentWidget(),presets.parentWidget())))
        buttons.button(QDialogButtonBox.StandardButton.Save).setText('保存')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('キャンセル')
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        box.addWidget(buttons)
        system_cpu.toggled.connect(refresh_preview)
        for check in hud_checks.values():
            check.toggled.connect(refresh_preview)
        for control in (*hud_sizes.values(),opacity):
            control.valueChanged.connect(refresh_preview)
        app_theme.currentIndexChanged.connect(lambda:self.appearance.apply(app_theme.currentData()))
        self.canvas.hud_preview = preview
        try:
            update_colors()
            accepted = dialog.exec()
        finally:
            dialog.deleteLater()
            self.appearance.apply(self.settings.app_theme)
            self.canvas.hud_preview = None
            self.canvas.update()
            preview.close()
            preview.deleteLater()
        if accepted:
            candidate = read_controls()
            if selected_profile:
                candidate = selected_profile[0]
            candidate.validate()
            Recognizer(candidate, self.base)
            candidate.save(self.config_path)
            previous = copy.deepcopy(self.settings)
            previous.app_theme = candidate.app_theme
            self.appearance.apply(candidate.app_theme)
            for name in (*sound_checks, *tones, 'combo_every', 'sound_volume','adaptive_batch',*speed_checks, 'speed_position', 'speed_corner', 'speed_font_size'):
                setattr(previous, name, getattr(candidate, name))
            self.hud.configure(candidate)
            for name in ('hud_auto','hud_enabled','hud_position','hud_positions','hud_opacity','hud_charts','hud_colors','hud_sizes','hud_theme','hud_designs','hud_system_cpu','hud_output'):
                setattr(previous,name,getattr(candidate,name))
            if self.result is not None and not self.hud.values:
                self.hud.observe(self.result,self.speed.samples,candidate)
            self.canvas.update()
            self.speed.configure(candidate)
            self.speed_label.setVisible(candidate.speed_main)
            self.mini.update()
            previous.no_pair_text = candidate.no_pair_text
            previous.idle_text = candidate.idle_text
            previous.found_pairs_text = candidate.found_pairs_text
            previous.recognizing_text = candidate.recognizing_text
            previous.searching_text = candidate.searching_text
            previous.show_blocked_on_main = candidate.show_blocked_on_main
            previous.auto_pair_trace = candidate.auto_pair_trace
            previous.target_effect = candidate.target_effect
            previous.grayscale_blocked = candidate.grayscale_blocked
            previous.show_free_on_main = candidate.show_free_on_main
            self.overlay.all_tiles = candidate.show_free_on_main
            self.overlay.show_blocked = candidate.show_blocked_on_main
            self.overlay.grayscale_blocked = candidate.grayscale_blocked
            previous.notice_font_size = candidate.notice_font_size
            self.canvas.notice.configure(candidate)
            self.canvas.update()
            self.overlay.update()
            previous.disjoint_pairs = candidate.disjoint_pairs
            previous.pair_ranks = candidate.pair_ranks
            previous.batch_pair_interval = candidate.batch_pair_interval
            previous.pair_click_interval = candidate.pair_click_interval
            previous.pair_count = candidate.pair_count
            previous.mini_window_enabled = candidate.mini_window_enabled
            self.mini_button.setVisible(candidate.mini_window_enabled)
            if not candidate.mini_window_enabled:
                self.mini.hide()
            previous.debug_mode = candidate.debug_mode
            previous.timeline_debug = candidate.timeline_debug
            if not (candidate.debug_mode and candidate.timeline_debug):
                self.timeline.clear()
            self.quick_button.setVisible(candidate.debug_mode)
            if not candidate.debug_mode:
                self.auto_meter = self.last_auto_meter = None
                self.auto_report.hide()
            self.canvas.review_enabled = candidate.debug_mode
            if not candidate.debug_mode:
                self.canvas.clear_review()
            self.settings = candidate
            if isinstance(self.provider,AdaptiveCapture):
                self.provider.configure(candidate.capture_mode)
            self.display_speed(self.result)
            self.gate.settings = candidate
            if not selected_profile and previous == candidate and self.result is not None:
                from .core import prioritize_pairs
                if hasattr(self.result, 'pinned_slots'):
                    del self.result.pinned_slots
                prioritize_pairs(self.result, candidate)
                self.canvas.pair = 0
                self.show_result()
                self.display_options()
                return
            if selected_profile:
                self.hwnd = self.frame = None
                self.stall_before = self.last_debug = None
                self.windows.setCurrentIndex(self.windows.findText(candidate.window_title))
            self.gate = StabilityGate(candidate)
            self.timer.setInterval(candidate.interval_ms)
            self.invalidate(True)
            self.status.setText('設定を保存しました。対象の再取得または画像の再認識を行ってください。')

    def manage_templates(self):
        self.pause()
        dialog = QDialog(self)
        dialog.setWindowTitle('登録した柄の見本')
        dialog.resize(850, 500)
        box = QVBoxLayout(dialog)
        box.addWidget(QLabel('柄IDとペアグループを修正できます。同じ柄の追加見本は同じID・グループに揃えてください。'))
        table = QTableWidget(len(self.settings.templates), 3)
        table.setHorizontalHeaderLabels(['柄ID', 'ペア判定グループ', '見本画像'])
        for row, entry in enumerate(self.settings.templates):
            for col, value in enumerate((entry['id'], entry.get('group') or entry['id'], entry['path'])):
                table.setItem(row, col, QTableWidgetItem(value))
        table.setColumnWidth(2, 450)
        box.addWidget(table)
        remove = QPushButton('選択した見本を登録から外す（画像ファイルは残します）')
        remove.clicked.connect(lambda: [table.removeRow(row) for row in sorted({i.row() for i in table.selectedIndexes()}, reverse=True)])
        box.addWidget(remove)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        box.addWidget(buttons)
        if dialog.exec():
            candidate = copy.deepcopy(self.settings)
            candidate.templates = []
            for row in range(table.rowCount()):
                pattern, group, path = (table.item(row, c).text().strip() for c in range(3))
                if not pattern or not path:
                    raise ValueError('柄IDと画像ファイル名は必須です')
                candidate.templates.append({'id': pattern, 'group': group or pattern, 'path': path})
            Recognizer(candidate, self.base)
            candidate.save(self.config_path)
            self.settings = candidate
            self.gate = StabilityGate(candidate)
            self.invalidate(True)

    @property
    def running(self):
        return self._running

    @running.setter
    def running(self, value):
        self._running = value
        self.session.active(value)
        label = '一時停止' if value else '開始'
        self.play_button.setToolTip(label)
        self.play_button.setAccessibleName(label)
        self.appearance.tool_icon(self.play_button)

    def toggle_playback(self):
        if self.running:
            self.pause()
        else:
            self.start()

    def start(self):
        self.selecting_region = self.canvas.region_drag = False
        if self.source != 'live' or not self.hwnd:
            raise ValueError('先に対象ウィンドウを設定してください')
        # Resume reviewed geometry/accessibility only if the next captured
        # frame still matches; never display the saved hints before validation.
        if self.result is not None and self.frame is not None:
            self.generation += 1
            self.overlay.hide()
            self.validated_frame = False
            self.gate.reset()
            for _ in range(self.settings.stable_frames):
                self.gate.push(self.image)
            self.canvas.notice.phase = 'idle'
            self.overlay.result = None
            self.canvas.update()
        else:
            self.invalidate(True)
        self.running = True
        self.status.setText('ライブ開始。ゲームウィンドウへ切り替えてください。')

    def pause(self):
        self.running = False
        self.invalidate()
        self.status.setText('一時停止。補助表示を隠しました。')

    def reset_board(self):
        self.invalidate(True)
        self.frame = None
        self.status.setText('過去の配置・修正・候補を破棄しました。')
        if self.source == 'file' and self.image is not None:
            self.recognize()

    def schedule_prefetch(self):
        self.prediction.started = None
        if self.fast_window is None or not self.settings.early_capture:
            return
        if self.settings.predict_settle:
            self.prediction.begin(self.fast_window[0])
        if self.batch_slots:
            return
        delay = self.prediction.delay if self.settings.predict_settle else 24
        self.early_token = self.generation
        self.early_timer.start(delay)
        self.timer.setInterval(delay+40)

    def can_prefetch(self, token):
        return (token == self.generation and self.fast_window is not None
                and self.settings.early_capture and self.zero_held and self.running
                and not self.batch_slots and not self.pending_pair_click and not self.autoplay.ticket
                and not self.autoplay.halted and not self.settings.check_failure
                and self.frame is not None and self.hwnd and active(self.hwnd))

    def prefetch_board(self):
        if not self.can_prefetch(self.early_token) or self.early_pool.activeThreadCount():
            return
        self.early_started = time.monotonic()
        job = CaptureJob(self.early_token,self.provider,self.hwnd,copy.copy(self.settings))
        job.meter = self.auto_meter
        job.purpose = '先行取得'
        job.signals.done.connect(self.prefetched)
        # Errors here simply leave the normal capture path in charge.
        self.early_pool.start(job)

    def prefetched(self, token, frame, capture_ms):
        if (not self.can_prefetch(token) or self.gate.count or frame.client_size != self.frame.client_size
                or frame.screen_rect != self.frame.screen_rect or capture_ms > 100):
            return
        _,before,tiles = self.fast_window
        if not autoplay.stock_unchanged(before,frame.image,self.settings):
            return
        for tile in tiles:
            x,y,w,h = map(round,tile.rect)
            if same_face_detail(before[y:y+h,x:x+w],frame.image[y:y+h,x:x+w]):
                return
        # Count the separation from *completion* so a queued capture or a
        # blocked provider cannot turn back-to-back frames into a stable pair.
        now = time.monotonic()
        if now-self.early_started > .10 or self.capture_started >= self.early_started:
            return
        self.early_sample = (token,now,frame)
        # Start the next independent sample from actual completion, not the
        # estimate made before capture. apply_prefetch still enforces 32 ms.
        self.timer.setInterval(35)

    def apply_prefetch(self, frame):
        sample,self.early_sample = self.early_sample,None
        if sample is None:
            return
        token,started,prior = sample
        if (not self.can_prefetch(token) or self.gate.count or not .032 <= self.capture_started-started <= .15
                or prior.screen_rect != frame.screen_rect or prior.client_size != frame.client_size
                or prior.image.shape != frame.image.shape):
            return
        self.gate.push(prior.image,fast=True)
        # Learn the request time, not provider latency: otherwise slow capture
        # would increase the predicted animation length on every pair.
        self.prediction.observe(self.early_started,self.gate.count,False)

    def end_fast_window(self):
        if self.fast_window is not None:
            self.fast_window = None
            if hasattr(self, 'early_timer'):
                self.early_timer.stop()
                self.early_sample = None
            self.gate.fast_gray = None
            self.timer.setTimerType(Qt.TimerType.CoarseTimer)
            self.timer.setInterval(self.settings.interval_ms)

    def start_fast_window(self, before, tiles):
        self.end_fast_window()
        s = self.settings
        if (self.zero_held and s.fast_settle and s.interval_ms == 100 and s.stable_frames == 3
                and not s.check_failure and not self.autoplay.ticket and len(tiles) == 2):
            self.timer.setTimerType(Qt.TimerType.PreciseTimer)
            self.fast_window = (time.monotonic(), before, tiles)
            self.timer.setInterval(50)

    def fast_sample(self, image):
        if self.fast_window is None:
            return False
        started, before, tiles = self.fast_window
        if (not self.zero_held or time.monotonic() - started > .45 or self.autoplay.ticket
                or not autoplay.stock_unchanged(before, image, self.settings)):
            self.end_fast_window()
            return False
        for tile in tiles:
            x,y,w,h = tile.rect
            if same_face_detail(before[y:y+h,x:x+w], image[y:y+h,x:x+w]):
                self.end_fast_window()
                return False
        return True

    def tick(self):
        if self.fast_window is not None and time.monotonic() - self.fast_window[0] > .45:
            self.end_fast_window()
        # The queue already captures the target before sending clicks.
        if (self.zero_held and self.batch_slots and not self.settings.check_failure
                and not self.autoplay.halted and self.settings.batch_pair_interval <= .25
                and (not self.autoplay.ticket or self.autoplay.quick_match)):
            return
        if not self.pending_pair_click and self.running and self.hwnd and active(self.hwnd) and not self.busy:
            if self.zero_held:
                pending = self.attempts.pending
                if pending and time.monotonic()-pending.started < self.settings.failure_wait:
                    self.gate.reset()
                    self.status.setText('取得結果を確認中…')
                    if isinstance(self.auto_meter,AutoMeter):
                        self.auto_meter.skip('確認待ち中の監視省略')
                    return
                if (self.fast_window and self.early_pool.activeThreadCount()
                        and self.fast_window[0] <= self.early_started
                        and time.monotonic()-self.early_started < .05):
                    if isinstance(self.auto_meter,AutoMeter):
                        self.auto_meter.skip('先行取得中の監視省略')
                    # An unusable prefetch must not cost a full prediction period.
                    self.timer.setInterval(18)
                    return
            if (isinstance(self.provider,AdaptiveCapture) and self.provider.stream is not None
                    and self.validated_frame and self.result is not None and self.image is not None
                    and not self.attempts.pending and not self.autoplay.ticket and not self.batch_slots
                    and self.fast_window is None and not self.preview_deadline
                    and time.monotonic()-self.capture_started < .32
                    and self.provider.unchanged_since(self.capture_started,self.image,self.hwnd,
                                                       self.settings.roi,self.settings.ignored_regions)):
                if isinstance(self.auto_meter,AutoMeter):
                    self.auto_meter.skip('WGC静止盤面・監視省略')
                return
            self.submit_capture()

    def clear_pair_preview(self):
        if self.preview_deadline:
            self.preview_deadline = 0.0
            self.overlay.result = self.canvas.result = None
            if not self.overlay.trace and not self.overlay.target_rects:
                self.overlay.hide()
            self.canvas.update()

    def update_pair_preview(self):
        if self.key_snapshot is not None:
            reference, preview = self.key_snapshot
            if reference.shape == self.image.shape:
                present = set()
                for tile in preview.tiles:
                    x,y,w,h = map(round,tile.rect)
                    if same_face_detail(reference[y:y+h,x:x+w], self.image[y:y+h,x:x+w]):
                        present.add(tile.index)
                preview.pinned_slots = {k:p for k,p in preview.pinned_slots.items() if present.issuperset(p)}
                preview.pairs = list(preview.pinned_slots.values())
                self.overlay.result = self.canvas.result = preview
                self.canvas.update()
                self.overlay.update()
                return
            self.key_snapshot = None
        # Display-only snapshot: provisional lines never become playable results.
        if self.result is not None and self.last_debug and self.last_debug[1] is self.result:
            first = self.canvas.pair
            pairs = self.result.pairs[first:first+self.settings.pair_count]
            previous = self.result
            self.preview_deadline = time.monotonic() + 1.5
        elif self.preview_deadline and self.overlay.result:
            previous = self.overlay.result
            pairs = previous.pairs
        else:
            return
        reference = self.last_debug[0]
        if time.monotonic() >= self.preview_deadline or reference.shape != self.image.shape:
            self.clear_pair_preview()
            return
        present = {}
        needed = {i for pair in pairs for i in pair}
        for tile in previous.tiles:
            if tile.index not in needed:
                continue
            x,y,w,h = map(round, tile.rect)
            old = reference[y:y+h,x:x+w]
            new = self.image[y:y+h,x:x+w]
            if same_face_detail(old, new):
                present[tile.index] = tile
        remaining = [pair for pair in pairs if all(i in present for i in pair)]
        if not remaining:
            self.clear_pair_preview()
            return
        indices = {i for pair in remaining for i in pair}
        preview = Result([present[i] for i in sorted(indices)], remaining)
        preview.preview_colors = getattr(previous, "preview_colors", {pair: i for i, pair in enumerate(pairs)})
        self.overlay.result = self.canvas.result = preview
        self.overlay.pair = self.canvas.pair = 0
        self.overlay.update()
        self.canvas.update()

    def follow_target(self):
        if self.running and self.settings.hud_enabled:
            if 'cpu' in self.settings.hud_charts:
                self.hud.stats.sample(self.settings.hud_system_cpu)
            if self.canvas.isVisible() and ('cpu' in self.settings.hud_charts or (self.zero_held and 'eta' in self.settings.hud_charts)):
                self.canvas.update()
        playing = (self.hud.audio_enabled and self.running and self.source=='live'
                   and self.hwnd and active(self.hwnd))
        self.hud.sound = self.hud.audio.update(playing,self.settings.hud_output)
        if playing and self.canvas.isVisible():
            self.canvas.update()
        # Reuse the overlay refresh timer. Animation does not request a capture.
        board = self.canvas.result
        if (board and getattr(board,'dashed_route',False) and board.hint_style[1]
                and self.canvas.isVisible() and self.canvas.review_snapshot is None):
            slots = displayed_slots(board,self.canvas.pair,self.canvas.pair_count)
            route = route_for(board,slots)
            if any(not any(set(pair)==set(p) for p in slots.values()) for pair in route[1:]):
                self.canvas.update()
        if self.preview_deadline and time.monotonic() >= self.preview_deadline:
            self.clear_pair_preview()
            self.pair_banner.setText('ペア線：盤面を確認中。')
        if isinstance(self.provider,AdaptiveCapture) and self.provider.stream is not None:
            if not self.running or self.source!='live' or not self.hwnd or not active(self.hwnd):
                self.provider.suspend()
        if self.source != 'live' or not self.hwnd or not active(self.hwnd):
            self.overlay.hide()
            self.hud.dismiss()
            self.validated_frame = False
            return
        try:
            x, y, w, h = client_geometry(self.hwnd)
            if self.frame and (w, h) != self.frame.client_size:
                self.invalidate(True)
                self.frame = None
                self.status.setText('表示サイズが変わりました。配置を再構築します。')
                return
            if self.running and (self.overlay.target_rects or self.settings.hud_enabled or self.canvas.notice.phase or
                    (self.frame and self.overlay.result and (self.validated_frame or self.preview_deadline))):
                rx, ry, rw, rh = roi_pixels(w, h, self.settings.roi)
                self.overlay.set_gray_source(self.image if self.overlay.show_blocked and self.overlay.grayscale_blocked else None)
                self.overlay.place((x+rx, y+ry, rw, rh))
            if self.running and self.settings.hud_auto and not self.selecting_region:
                rx,ry,rw,rh = roi_pixels(w,h,self.settings.roi)
                self.hud.sync((x+rx,y+ry,rw,rh),self.settings)
            elif self.hud.isVisible():
                self.hud.dismiss()
        except Exception:
            self.overlay.hide()
            self.hud.dismiss()

    def submit_capture(self):
        if self.busy:
            return
        self.busy = True
        self.capture_started = time.monotonic()
        if self.fast_window is not None:
            self.early_timer.stop()
            if self.timer.interval() != 50:
                self.timer.setInterval(50)
        job = CaptureJob(self.generation, self.provider, self.hwnd, copy.deepcopy(self.settings))
        job.live = self.running
        job.meter = self.auto_meter
        if self.attempts.pending or self.autoplay.ticket:
            job.purpose = '取得確認'
        elif self.fast_window or self.gate.count or not self.validated_frame:
            job.purpose = '盤面安定確認'
        job.signals.done.connect(self.captured)
        job.signals.failed.connect(self.failed)
        self.pool.start(job)

    def captured(self, token, frame, capture_ms):
        self.busy = False
        if token != self.generation:
            return
        if self.frame is not None and (self.frame.client_size != frame.client_size
                or self.image is None or self.image.shape != frame.image.shape):
            # A resized board may look identical after thumbnail normalisation,
            # but saved rectangles/accessibility cannot be reused at a new size.
            self.invalidate(True)
        self.frame = frame
        self.capture_ms = capture_ms or 0.
        self.image = frame.image
        if self.selecting_region:
            self.canvas.set_image(self.image)
            return
        if not self.running and not self.settings.templates:
            guessed = infer_size(self.image)
            if guessed:
                self.settings.tile_width, self.settings.tile_height = guessed
        gate_image = self.image
        if self.running and self.result and self.last_debug and self.last_debug[1] is self.result:
            reference = self.last_debug[0]
            if reference is not None and selection_highlight(reference, self.image, self.result.tiles,
                                                             self.settings.ignored_regions):
                gate_image = reference
        pending = self.attempts.pending
        if pending and time.monotonic()-pending.started < self.settings.failure_wait:
            self.gate.reset()
            self.status.setText('取得結果を確認中…')
            return
        if (self.fast_window and self.zero_held and not self.batch_slots
                and predict_capture(self.settings) and self.early_sample is None
                and self.prediction.started == self.fast_window[0]
                and self.prediction.local_wait(self.fast_window[1],gate_image,self.fast_window[2],
                                               time.monotonic()-self.fast_window[0])):
            # Do not let a still-visible tile seed a stable run.
            self.gate.reset()
            self.validated_frame = False
            self.prediction.stable_since = None
            self.timer.setInterval(max(45,min(80,round(self.capture_ms+18))))
            self.auto_wait('盤面安定待ち')
            self.update_transition_image()
            if isinstance(self.auto_meter,AutoMeter):
                self.auto_meter.skip('牌周辺の変化待ちで全体比較省略')
                self.auto_meter.stability('取得牌の移動・消去待ち')
            return
        local = self.local_check
        if local and (not self.zero_held or local.token != self.generation
                      or time.monotonic()-local.start > 2.5):
            self.local_check = local = None
        scene = getattr(local,'scene',None)
        stock,flying = 'same',False
        if (scene and not self.batch_slots and not self.pending_pair_click and not self.autoplay.ticket
                and predict_capture(self.settings) and gate_image is self.image
                and scene.original.shape == self.image.shape):
            gate_image,stock,flying = scene.observe(self.image,self.settings)
            if isinstance(self.auto_meter,AutoMeter):
                if stock == 'effect':
                    self.auto_meter.skip('保有枠の背景演出を除外')
                if gate_image is not self.image and stock != 'effect':
                    self.auto_meter.skip('牌の外の背景変化を除外')
                if flying:
                    self.auto_meter.skip('保有方向への移動候補')
                if scene.ready and stock == 'changed':
                    self.auto_meter.skip('盤面一致・保有変化あり')
            if (self.zero_held and (flying or stock == 'changed')
                    and .06 <= time.monotonic()-local.start < .7 and self.draft_attempt != self.generation
                    and self.settings.draft_enabled and self.settings.parallel_chain and not self.draft_pool.activeThreadCount()):
                forecast = self.autoplay.projection
                if forecast is not None and forecast.survivors:
                    preview = forecast.preview(self.image,self.settings,scene)
                    if preview is not None:
                        self.start_draft(preview)
            if flying and time.monotonic()-local.start < .7:
                self.gate.reset()
                self.validated_frame = False
                self.auto_wait('盤面安定待ち')
                if isinstance(self.auto_meter,AutoMeter):
                    self.auto_meter.stability('保有方向への移動候補')
                self.update_transition_image()
                return
        evidence = None
        if (local and not self.batch_slots and not self.pending_pair_click and not self.autoplay.ticket
                and predict_capture(self.settings) and self.settings.stable_frames == 3
                and self.settings.interval_ms == 100 and (gate_image is self.image or scene)):
            evidence = local.sample(gate_image,self.settings,self.capture_started)
        old_anchor = self.gate.anchor
        if self.fast_sample(gate_image):
            self.apply_prefetch(frame)
            if (not self.gate.count and self.gate.accepted is None and evidence in ('first','stable')
                    and scene and not flying and stock == 'same' and gate_image is frame.image
                    and self.running and not self.autoplay.halted):
                proof = observations.stable(frame,local,scene,self.settings,time.monotonic())
                if proof:
                    prior = frame.evidence[2]
                    if proof == 'WGC牌周辺一致・背景変化のみ':
                        # Normalize only the verified background differences in the earlier sample.
                        prior = prior.copy()
                        cv2.copyTo(frame.image,cv2.bitwise_not(scene.mask),prior)
                    self.gate.push(prior,fast=True)
                    if isinstance(self.auto_meter,AutoMeter):
                        self.auto_meter.skip(proof)
            status = self.gate.push(gate_image, fast=True)
            if status == 'moving' and self.gate.count == 1 and predict_capture(self.settings):
                self.timer.setInterval(max(35,min(60,round(self.capture_ms+7))))
            if status != 'moving' or (self.gate.count >= 2 and not predict_capture(self.settings)):
                self.end_fast_window()
            elif self.gate.count >= 2:
                # Two close but non-identical frames still need a full third check.
                # Keep the fast cadence for that check, not the idle poll interval.
                self.timer.setInterval(max(40,min(100,round(self.capture_ms+10))))
        else:
            # After the fast window, require local stability AND exact whole-board
            # agreement for the two-frame path. Otherwise use the regular gate.
            if evidence != 'stable':
                self.gate.fast_gray = None
            status = self.gate.push(gate_image,fast=evidence is not None)
        if self.zero_held and self.prediction.started is not None and not self.batch_slots:
            self.prediction.observe(self.capture_started,self.gate.count,status == 'ready')
        if not self.running:
            self.canvas.set_image(self.image)
            self.submit_analysis()
        elif status == 'moving':
            if not self.batch_slots and not self.pending_pair_click:
                self.auto_wait('盤面安定待ち')
                if isinstance(self.auto_meter,AutoMeter):
                    if self.gate.count > 1:
                        reason,zones = '連続一致の確認',()
                    else:
                        reason,zones = settling.motion(old_anchor,self.gate.anchor,self.settings,
                            local.rects if local else (),self.image.shape)
                    if zones and getattr(self.auto_meter,'background',None) is None:
                        self.auto_meter.background = self.image
                    self.auto_meter.stability(reason,zones)
                if self.zero_held and self.settings.draft_enabled:
                    if flying or (stock == 'changed' and scene and not scene.ready):
                        if isinstance(self.auto_meter,AutoMeter):
                            self.auto_meter.skip('仮認識保留・移動中')
                    elif self.gate.count >= 2 or evidence == 'first' or (scene and scene.ready):
                        self.start_draft()
                    elif isinstance(self.auto_meter,AutoMeter):
                        self.auto_meter.skip('仮認識保留・一致サンプル待ち')
            if self.validated_frame and self.recording():
                self.timeline.add(self.image,None,self.settings,'盤面変化')
            self.plan_stop.set()
            self.canvas.notice.phase = 'idle'
            self.validated_frame = False
            self.update_pair_preview()
            if not self.preview_deadline and self.key_snapshot is None:
                self.overlay.result = self.canvas.result = None
            self.result = None
            self.table.setRowCount(0)
            self.update_transition_image()
            self.status.setText('盤面の安定を待っています。')
            self.pair_banner.setText('ペア線：両方の牌が残っている直前の候補を一時表示中。' if self.preview_deadline else 'ペア線：盤面を確認中。')
        elif status == 'ready':
            if not self.pending_pair_click:
                self.auto_wait('その他')
            if self.preview_deadline:
                self.update_pair_preview()
            self.validated_frame = True
            self.canvas.set_image(self.image)
            if not self.accept_draft():
                self.submit_analysis()
        elif status == 'unchanged':
            if self.result is not None:
                self.canvas.notice.phase = None
                self.overlay.result = self.result
            self.validated_frame = True
            self.update_transition_image()

    def update_transition_image(self):
        # Keep the latest pixels for debug and mini even when skipping a repaint.
        now = time.monotonic()
        if (self.zero_held and self.canvas.image is not None
                and self.canvas.image.shape == self.image.shape and now < self.preview_due):
            self.canvas.image = self.image
            return
        self.preview_due = now + .12 if self.zero_held else 0.
        self.canvas.set_image(self.image)

    def recognize(self):
        self.invalidate(True)
        if self.source == 'live':
            if self.hwnd:
                self.submit_capture()
        elif self.image is not None:
            self.submit_analysis()

    def start_draft(self, preview=None):
        if not self.settings.draft_enabled:
            return
        reason = None
        if not self.zero_held or self.source != 'live' or not active(self.hwnd):
            reason = '対象外'
        elif (not predict_capture(self.settings) or not self.settings.parallel_chain
              or not self.settings.lookahead or not self.settings.reserve_chain):
            reason = '設定'
        elif self.busy or self.batch_slots or self.pending_pair_click or self.draft_pool.activeThreadCount():
            reason = '処理中'
        elif self.autoplay.halted or self.autoplay.ticket or self.attempts.pending:
            reason = '取得結果の確認中'
        elif self.draft_attempt == self.generation:
            return
        elif self.local_check is None and self.gate.count < 2:
            reason = '初回比較待ち'
        if reason:
            if isinstance(self.auto_meter,AutoMeter):
                self.auto_meter.skip('仮認識保留・'+reason)
            return
        self.draft_attempt = self.generation
        if self.settings.draft_throttle and self.draft_control.suppress(self.generation) is True:
            if isinstance(self.auto_meter,AutoMeter):
                self.auto_meter.skip('仮認識を自動抑制')
            return
        setup_started = time.perf_counter()
        try:
            cache = settling.fork_cache(self.cache,self.settings,self.base)
        except Exception as exc:
            if isinstance(self.auto_meter,AutoMeter):
                self.auto_meter.skip('仮認識準備失敗')
            self.log_event('仮認識の準備を中止',reason=str(exc))
            return
        self.draft_serial += 1
        job = AnalyzeJob(self.draft_serial,self.image.copy() if preview is None else preview,
                         copy.deepcopy(self.settings),
                         self.base,cache,self.capture_ms)
        job.speculative = True
        job.draft_board_only = bool(self.settings.stock_regions)
        job.generation = self.generation
        job.hwnd = self.hwnd
        job.geometry = (self.frame.client_size,self.frame.screen_rect)
        job.waiting = job.expired = job.finished = False
        job.output = None
        job.meter = self.auto_meter
        job.signals.done.connect(self.draft_done)
        job.signals.failed.connect(self.draft_failed)
        self.draft = job
        if isinstance(self.auto_meter,AutoMeter):
            self.auto_meter.draft_setup += time.perf_counter()-setup_started
            self.auto_meter.skip('仮認識開始')
            if job.draft_board_only:
                self.auto_meter.skip('軽量仮認識（盤面のみ）')
            if preview is not None:
                self.auto_meter.skip('演出中の予測盤面で仮認識')
        self.draft_pool.start(job)

    def draft_done(self, serial, image, result):
        job = self.draft
        if job is None or job.token != serial:
            return
        job.finished = True
        job.output = result
        if job.waiting:
            self.busy = False
            if job.generation != self.generation:
                if isinstance(job.meter,AutoMeter):
                    job.meter.skip('仮認識破棄・盤面世代変更')
                self.draft = None
                return
            if not self.accept_draft():
                self.submit_analysis()

    def draft_failed(self, serial, message):
        self.log_event('仮認識を中止',reason=message)
        self.draft_done(serial,None,None)

    def accept_draft(self):
        job = self.draft
        if job is None:
            return False
        self.draft = None
        def discard(reason):
            if isinstance(self.auto_meter,AutoMeter):
                self.auto_meter.skip('仮認識破棄・'+reason)
            return False

        if job.expired or not self.zero_held or not self.running:
            return discard('オート終了')
        if job.generation != self.generation:
            return discard('盤面世代変更')
        if not self.validated_frame or self.pending_pair_click or self.batch_slots:
            return discard('盤面未確定またはキュー変更')
        if self.hwnd != job.hwnd or self.frame is None or not active(self.hwnd):
            return discard('対象変更')
        if job.geometry != (self.frame.client_size,self.frame.screen_rect):
            return discard('位置・サイズ変更')
        if job.settings != self.settings:
            return discard('設定変更')
        if job.finished and job.output is None:
            return discard('仮認識失敗')
        tiles = (job.output.tiles if job.finished else
                 getattr(getattr(self.local_check,'scene',None),'tiles',()))
        match = settling.compare_draft(job.image,self.image,self.settings,tiles)
        if match != '一致' and not (job.draft_board_only and match == '保有のみ'):
            if job.finished and (not self.settings.templates or
                    (job.cache.template_watch is not None and job.cache.template_watch.unchanged())):
                added = projection.reuse_faces(self.cache,job.cache)
                if added and isinstance(self.auto_meter,AutoMeter):
                    self.auto_meter.imports(added=added)
                    self.auto_meter.skip('仮認識から柄照合キャッシュを補完')
            if self.settings.draft_throttle:
                self.draft_control.feedback(False)
            return discard(match+('・処理中' if not job.finished else ''))
        if not job.finished:
            job.waiting = True
            self.draft = job
            self.busy = True
            self.set_notice_phase(self.generation,'recognizing')
            return True
        if self.settings.templates and (job.cache.template_watch is None
                                       or not job.cache.template_watch.unchanged()):
            if isinstance(self.auto_meter,AutoMeter):
                self.auto_meter.skip('仮認識破棄（見本再確認）')
            return False
        self.draft_control.feedback(True)
        self.cache = job.cache
        if job.draft_board_only:
            if isinstance(self.auto_meter,AutoMeter):
                self.auto_meter.skip('仮認識採用・保有再照合' if match == '保有のみ' else '仮認識採用・盤面一致')
            self.submit_analysis(reuse_board=job.output)
            return True
        if self.settings.speed_details:
            job.output.performance['capture_ms'] = round(self.capture_ms,2)
        if isinstance(self.auto_meter,AutoMeter):
            self.auto_meter.skip('仮認識採用')
        self.analyzed(self.generation,self.image,job.output)
        return True

    def submit_analysis(self, reuse_board=None):
        if self.busy or self.image is None:
            return
        self.busy = True
        job = AnalyzeJob(self.generation, self.image.copy(), copy.deepcopy(self.settings), self.base,
                         self.cache, self.capture_ms if self.source == 'live' else 0.)
        job.reuse_board = reuse_board
        self.set_notice_phase(self.generation, 'recognizing')
        job.signals.searching.connect(self.pair_search_started)
        job.meter = self.auto_meter
        job.signals.done.connect(self.analyzed)
        job.signals.failed.connect(self.failed)
        self.pool.start(job)

    def pair_search_started(self, token):
        self.set_notice_phase(token, 'searching')

    def set_notice_phase(self, token, phase):
        if token == self.generation:
            self.canvas.notice.phase = phase
            self.canvas.update()
            self.overlay.update()
            if self.running:
                self.follow_target()

    def success_done(self, token, message, unused):
        self.success_jobs -= 1
        if message:
            self.log_event(message)
            if '上限' in message or '失敗' in message:
                self.status.setText(message)

    def case_done(self, token, message, unused):
        self.case_busy = False
        if '上限' in message or '失敗' in message:
            self.status.setText(message)

    def collect_case(self, image, result, failure):
        from .improve import reasons
        from .scoring import recognition_settings
        if self.case_busy or (not failure and time.monotonic()<self.case_after):
            return
        flags = reasons(self.last_debug[1] if self.last_debug else None,result,failure)
        if not flags:
            return
        data = result.to_dict()
        data.update(reasons=flags,app_version=__version__,
                    recognition_settings=copy.deepcopy(recognition_settings(self.settings)))
        job = CaseJob(self.debug_directory(),image.copy(),data,self.settings.case_limit_mb)
        job.signals.done.connect(self.case_done)
        self.case_after = time.monotonic()+3.
        self.case_busy = True
        self.timeline_pool.start(job)

    def analyzed(self, token, image, result):
        self.busy = False
        if token != self.generation:
            return
        self.cancel_chain()
        failed_attempt = None
        pending = self.attempts.pending
        if self.settings.check_failure and self.source == 'live':
            failed_attempt = self.attempts.resolve(image, result, self.settings)
            if self.batch_slots:
                # Preserve order, but never dispatch a now blocked or excluded pair.
                lookup = {t.index:t for t in result.tiles}
                valid = [(lookup[i],lookup[j]) for i,j in getattr(result,'candidate_pairs',result.pairs)]
                self.batch_slots[:] = [entry for entry in self.batch_slots if any(
                    all(any(same_queue_tile(t,q) for q in pair) for t in entry[0]) for pair in valid)]
        recovered = 0
        tray_cleared = False
        tray_pair = False
        if self.source == 'live':
            auto = self.autoplay
            forecast,auto.projection = auto.projection,None
            if forecast is not None and forecast.valid:
                matched = forecast.expected == projection.stock(result)
                if isinstance(self.auto_meter,AutoMeter):
                    self.auto_meter.skip('保有予測一致' if matched else '保有予測不一致・'+
                                         autoplay.stock_reason(forecast.expected,projection.stock(result)))
                if not matched:
                    self.batch_slots = self.key_snapshot = self.held_batch_result = None
                    self.reservation = auto.recent_pair = auto.tray_sample = None
                    self.log_event('保有予測と不一致・キュー破棄')
            if auto.ticket:
                tray_pair = auto.ticket[3]
                confirmed = auto.verify_stock(result)
                tray_cleared = auto.cleared
                message = ('保有マスで自動消去を確認' if tray_cleared else
                           '保有マスへの移動を確認' if confirmed else '保有移動を確認できず停止。0キーを離してください')
                self.log_event(message)
                self.session.record(message)
            if self.settings.auto_recover and (auto.pending or auto.blocked):
                recovered = auto.recover(image,result,self.settings)
                if recovered:
                    if tray_pair:
                        auto.halted = False
                    self.batch_slots = None
                    self.held_batch_result = self.reservation = None
                    self.log_event('失敗ペアを除外',count=recovered,remaining=len(result.pairs))
                    self.session.record(f'両牌が残った{recovered}組を除外')
        if self.success_pending:
            if (self.source == 'live' and self.settings.debug_mode and self.settings.collect_success
                    and self.success_jobs < 2 and not failed_attempt and not recovered):
                job = SuccessJob(self.debug_directory(),list(self.success_pending),image,
                                 copy.deepcopy(result),self.settings.success_limit_mb)
                job.signals.done.connect(self.success_done)
                self.success_jobs += 1
                self.timeline_pool.start(job)
            self.success_pending.clear()
        if self.source == 'live' and self.settings.debug_mode and self.settings.collect_cases:
            self.collect_case(image,result,bool(failed_attempt or recovered))
        if self.recording():
            result.timeline_id = self.timeline.add(image,result,self.settings,
                capture_ms=round(self.capture_ms or 0.,2), pairs=result.pairs,
                elapsed_ms=round(result.elapsed_ms,2), count=len(result.tiles))
            if pending:
                self.log_event('取得失敗' if failed_attempt else '両牌の残存なし・未確定',
                               attempted=[t.index for t in pending.faces],
                               excluded=bool(failed_attempt and self.settings.exclude_failure and
                                   self.attempts.counts[pending.key]>=self.settings.failure_limit))
        if self.reservation:
            if not failed_attempt and self.zero_held:
                result.confirmed_chain, reason = planner.check_reservation(self.reservation,result)
                self.session.predictions += 1
                if result.confirmed_chain:
                    self.session.hits += 1
                    self.log_event('予約確定',pair=result.confirmed_chain)
                else:
                    self.log_event('予約解除',reason=reason)
            else:
                self.log_event('予約解除',reason='取得失敗' if failed_attempt else '0キー解除')
            self.reservation = None
        if self.source == 'live':
            if tray_cleared:
                if not tray_pair:
                    self.session.sent[1] += 1
                    self.session.run += 1
                    self.session.longest = max(self.session.run,self.session.longest)
                    self.sound('pair')
                self.session.pending.clear()
                self.session.disappeared += 1
            self.session.observe(result.elapsed_ms,failed_attempt or recovered,result)
            self.session.failed += max(0,recovered-1)
            if tray_pair and not tray_cleared:
                self.combo.reset()
            if tray_cleared and (self.combo.pending or (not tray_pair and self.zero_held)):
                self.combo.pending.clear()
                self.combo.count += 1
                if self.combo.count % self.settings.combo_every == 0:
                    self.sound('combo')
            if self.combo.pending:
                milestones = self.combo.resolve(result,image,self.settings.combo_every,failed_attempt)
                for n,count in enumerate(milestones):
                    self.session.record(f'オート {count}組連続（消失推定）')
                    if n==0:
                        self.sound('combo')
                    else:
                        QTimer.singleShot(n*180,self,lambda:self.sound('combo'))
                if not self.zero_held:
                    self.combo.reset()
            if failed_attempt or recovered:
                self.sound('failure')
        self.speed.samples.append(result.elapsed_ms)
        if self.settings.hud_enabled or self.settings.hud_auto:
            self.hud.stats.scan = getattr(result,'scan_cpu',None)
            if self.source=='live':
                self.hud.stats.resolve(result.tiles,failed_attempt or recovered,same_queue_tile)
            self.hud.observe(result,self.speed.samples,self.settings)
            if self.hud.latched and not result.tiles:
                self.hud.stop()
        self.display_speed(result)
        self.canvas.notice.phase = None
        self.preview_deadline = 0.0
        if self.key_snapshot is not None:
            _, previous = self.key_snapshot
            survivors = reconcile_slots(previous, result)
            if survivors:
                result.pinned_slots = survivors
            self.key_snapshot = None
        self.result = result
        if self.settings.auto_register:
            registered = {entry['id'] for entry in self.settings.templates}
            for tile in result.tiles:
                if not tile.pattern or not tile.pattern.startswith('自動-') or tile.pattern in registered:
                    continue
                x, y, w, h = tile.rect
                path = self.base/'templates'/(tile.pattern+'.png')
                path.parent.mkdir(exist_ok=True)
                write_image(path, image[y:y+h, x:x+w])
                self.settings.templates.append(dict(id=tile.pattern, group=tile.pattern, path='templates/'+path.name))
                registered.add(tile.pattern)
                self.settings.save(self.config_path)
        if result.face_size:
            self.settings.tile_width, self.settings.tile_height = result.face_size
        self.canvas.pair = 0
        self.show_result()
        if self.zero_held:
            self.auto_wait('次ペア待ち' if self.result.pairs else 'その他')
            self.schedule_auto()
        if self.autoplay.halted:
            self.status.setText('保有移動を確認できず停止。盤面を確認し、0キーを離してください。')
        elif recovered:
            self.status.setText(f'取得できなかった{recovered}組を除外。別の候補を探します。')
        if failed_attempt:
            self.status.setText('取得後も2枚が残っています。失敗として記録しました。')
            if self.settings.save_failure:
                log = FailureLog(self.debug_directory(), failed_attempt, image, copy.deepcopy(self.settings),
                                 time.monotonic()-failed_attempt.started)
                log.signals.failed.connect(self.failure_log_error)
                self.pool.start(log)

    def failure_log_error(self, token, message):
        self.status.setText(f'失敗記録を保存できませんでした。{message}')

    def failed(self, token, message):
        self.busy = False
        if token == self.generation:
            self.invalidate(True)
            self.running = False
            self.status.setText('停止: ' + message)

    def display_speed(self, result):
        samples = self.speed.samples
        if not samples:
            return
        text = f'認識 {samples[-1]:.0f} ms　直近{len(samples)}回平均 {sum(samples)/len(samples):.0f} ms'
        if len(samples) > 1:
            text += f'　前回差 {samples[-1]-samples[-2]:+.0f} ms'
        timing = getattr(result, 'performance', None)
        if timing and self.settings.speed_details:
            parts = [('準備', 'preparation'), ('保有', 'stock'), ('位置', 'detection'),
                     ('柄', 'classification'), ('取得可否', 'access'), ('盤面解析', 'theme'),
                     ('ペア・段数', 'pairs_and_layers'), ('その他', 'other')]
            text += '\n' + ' / '.join(f'{name} {timing.get(key+"_ms", 0):.1f}' for name, key in parts)
            text += f" ms　見本準備 {timing.get('preparation_ms',0):.2f} ms　柄の再利用 {timing['cache_hits']}件　差分処理 {timing.get('reused_masks', 0)}層　局所 {timing.get('local_regions', 0)}領域　牌の再利用 {timing.get('reused_tiles', 0)}枚　画面取得（別計測） {timing.get('capture_ms', 0):.1f} ms"
            if 'cpu_count' in timing:
                text += (f"\n論理CPU {timing['cpu_count']}　OpenCV 上限 {timing['cv_threads']}スレッド"
                         f"　差分処理 上限 {timing['mask_workers']}ワーカー")
            if timing.get('grid_reused') or timing.get('reused_probes'):
                text += f"　配置{'再利用' if timing.get('grid_reused') else '再推定'}・柄の探索省略 {timing.get('reused_probes',0)}箇所"
                if timing.get('grid_matches'):
                    text += f"　配置照合 {timing['grid_matches']}枚"
        if self.settings.speed_details and hasattr(result,'plan_info'):
            info = result.plan_info
            text += (f"\n先読み {info['elapsed_ms']:.2f} ms　{info['nodes']}局面　深さ{info['depth']}手"
                     f"　予約候補{info['reserved']}組　全消し{'あり' if info['clear'] else '未確認'}"
                     + ('　時間上限' if info['timed_out'] else ''))
        self.speed_label.setText(text)
        self.mini.update()

    def plan_ready(self, token, board, payload):
        stop,plan = payload
        if self.planning_board is board and stop is self.plan_stop:
            self.planning_board = None
        if stop.is_set() or board is not self.result or self.pending_pair_click:
            return
        planner.apply_plan(board,self.settings,plan)
        self.schedule_auto()
        board.auto_stock_ready = bool(not self.autoplay.halted and not self.autoplay.blocked and
            autoplay.stock_target(board,self.settings,self.autoplay.moved))
        if self.settings.plan_debug:
            self.log_event('先読み',source=getattr(board,'timeline_id',None),**board.plan_info)
        if self.held_batch_result is board and self.batch_slots and self.zero_held:
            # Refresh queue metadata when the hotkey poll ran before the worker.
            if self.last_debug and self.last_debug[1] is board:
                for _, frame, snapshot, _, _ in self.batch_slots:
                    if frame is self.last_debug[0]:
                        snapshot.routes = board.routes
        if hasattr(board,'pinned_slots'):
            valid = {frozenset(p) for p in board.pairs}
            board.pinned_slots = {i:p for i,p in board.pinned_slots.items() if frozenset(p) in valid}
            if not board.pinned_slots:
                del board.pinned_slots
        self.canvas.notice.count = len(board.pairs)
        self.pair_banner.setText(guide_text(board))
        self.canvas.update()
        self.overlay.update()
        self.display_speed(board)

    def plan_failed(self, token, message):
        self.planning_board = None
        self.status.setText('通常のペア選択を継続します。先読みエラー ' + message)

    def show_result(self):
        if not self.result:
            return
        self.canvas.notice.phase = None
        self.plan_stop.set()
        self.planning_board = None
        for attr in ('strategy','next_choices','auto_stock_ready','plan_info','routes','route_scores','dashed_route','hint_style','preview_paths','danger_pairs','advice'):
            if hasattr(self.result,attr):
                delattr(self.result,attr)
        if self.settings.lookahead and (self.result.pairs or
                (self.settings.suggest_stock and self.settings.stock_regions and self.result.tiles)):
            self.plan_stop = Event()
            self.planning_board = self.result
            job = PlanJob(self.result,self.settings,self.plan_stop)
            job.signals.done.connect(self.plan_ready)
            job.signals.failed.connect(self.plan_failed)
            self.plan_pool.start(job)
        self.canvas.notice.count = len(self.result.pairs)
        self.canvas.pair_count = self.overlay.pair_count = self.settings.pair_count
        self.overlay.pair = self.canvas.pair
        self.canvas.result = self.result
        self.last_debug = (self.canvas.image, self.result, copy.deepcopy(self.settings))
        if self.settings.debug_mode and self.source=='live' and self.validated_frame:
            self.stall_before = self.last_debug[:2]
        free_count = sum(t.state=='取れる' for t in self.result.tiles)
        self.pair_banner.setText(f'検出 {len(self.result.tiles)}枚　｜　取得可 {free_count}枚　｜　{len(self.result.pairs)}組　　'+pair_status(self.result))
        self.overlay.result = self.result if self.running else None
        self.table_pending = self.zero_held and self.table.isHidden()
        if self.table_pending:
            self.table.setRowCount(0)
        else:
            self.populate_table()
        self.display_options()
        recognized = sum(t.pattern is not None for t in self.result.tiles)
        patterns = len({t['id'] for t in self.settings.templates})
        if self.result.certified:
            geometry_notice = '配置確認済み。候補の順番は最善手を意味しません。'
        elif any(t.access_confirmed for t in self.result.tiles):
            geometry_notice = '個別の空き確認を使用中。未確認の牌は保留し、画面変化で確認を解除します。'
        elif any(t.auto_reason for t in self.result.tiles):
            geometry_notice = '画像からペアを自動判定しています。縁・側面が曖昧な牌は保留し、絶対段数は断定しません。'
        else:
            geometry_notice = '取れる牌を個別に確認するか、段数・配置全体を修正して確認してください。'
        paired_tiles = len({index for pair in self.result.pairs for index in pair})
        self.status.setText(f'位置候補 {len(self.result.tiles)}件 / 柄を認識 {recognized}件 / 見本 {patterns}柄・{len(self.settings.templates)}枚 / 自由 {paired_tiles}枚（{len(self.result.pairs)}組のペア）。'
                            + geometry_notice)
        if not self.settings.templates:
            self.status.setText(self.status.text() + ' 柄の見本が未登録です。牌を選んで登録してください。')
        if self.canvas.selected_tile is not None:
            self.pick_tile(self.canvas.selected_tile)

    def ensure_table(self, shown=True):
        if shown and self.table_pending and self.result is not None:
            self.populate_table()

    def populate_table(self):
        self.table_pending = False
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.result.tiles))
        readonly = {0, 6, 10, 11, 12}
        for row, tile in enumerate(self.result.tiles):
            values = [tile.index, *tile.rect, tile.pattern or '?', f'{tile.confidence:.3f}',
                      f'{tile.board_x:.4f}', f'{tile.board_y:.4f}', tile.level if tile.level is not None else '?', tile.state, tile.reason, tile.visual.get('estimated_layer') if tile.visual.get('estimated_layer') is not None else '?']
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setToolTip(str(value))
                if col in readonly:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, col, item)
        self.table.blockSignals(False)


    def pick_tile(self, index):
        if not self.result:
            return
        row = next((row for row, tile in enumerate(self.result.tiles) if tile.index == index), None)
        if row is None:
            return
        self.ensure_table()
        self.table.selectRow(row)
        self.table.scrollToItem(self.table.item(row, 0))
        self.table_selection_changed()

    def table_selection_changed(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not self.result or not rows or rows[0] >= len(self.result.tiles):
            self.canvas.selected_tile = None
            self.tile_preview.clear()
            self.canvas.update()
            return
        tile = self.result.tiles[rows[0]]
        self.canvas.selected_tile = tile.index
        x, y, w, h = (round(v) for v in tile.rect)
        crop = self.image[y:y+h, x:x+w]
        if crop.size:
            self.tile_preview.setPixmap(pixmap(crop).scaled(60, 80, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        if not self.settings.templates:
            reason = '柄の見本が未登録です'
        elif tile.pattern is None:
            reason = f'柄不明: 最良スコア {tile.confidence:.3f} / 次点 {tile.runner_up:.3f}（しきい値 {self.settings.threshold:.3f}、必要差 {self.settings.ambiguity_margin:.3f}）'
        else:
            reason = f'柄 {tile.pattern} / スコア {tile.confidence:.3f}'
        if tile.access_confirmed:
            reason += ' / 空きを手動確認済み'
        self.selection_info.setText(f'選択: #{tile.index}　表面 {w}×{h}px\n{reason}\n隣の牌や隠れた部分が入っていないか、登録画面で確認してください。')
        self.canvas.update()

    def register_selected_template(self):
        if self.busy:
            raise ValueError('画像処理の完了後に登録してください')
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not rows or not self.result:
            raise ValueError('画像の牌をクリック、または表の行を選択してください')
        tiles = self.read_table()
        tile = tiles[rows[0]]
        x, y, w, h = (round(v) for v in tile.rect)
        self.result.tiles = tiles
        self.register_template(self.image[y:y+h, x:x+w], tile.pattern or '')

    def display_options(self):
        self.canvas.debug = not self.raw_box.isChecked()
        self.overlay.pair = self.canvas.pair
        self.canvas.update()
        self.overlay.update()

    def finish_auto_meter(self):
        self.local_check = None
        self.autoplay.projection = None
        if self.draft is not None:
            self.draft.expired = True
        self.batch_wake.stop()
        meter,self.auto_meter = self.auto_meter,None
        if meter is not None and self.settings.debug_mode:
            if isinstance(self.provider,AdaptiveCapture):
                meter.stream_events = self.provider.events.copy()-self.event_baseline
                meter.stream_stats = tuple(a-b for a,b in zip(self.provider.stream_stats(),self.stream_baseline))
                meter.capture_monitor = (tuple(a-b for a,b in zip(self.provider.counts,self.capture_baseline)),
                                         self.provider.reason)
            meter.finish()
            if meter.zones and getattr(meter,'background',None) is not None:
                meter.map_image = settling.heatmap(meter.background,meter.zones)
                meter.background = None
            self.last_auto_meter = meter
            self.auto_report.setText(meter.summary()+'　詳細…')
            self.auto_report.setToolTip(meter.details())
            self.auto_report.show()

    def show_auto_report(self):
        if self.settings.debug_mode and self.last_auto_meter is not None:
            details = self.last_auto_meter.details()
            dialog = QDialog(self)
            dialog.setWindowTitle('オート実行結果')
            layout = QVBoxLayout(dialog)
            report = QPlainTextEdit(details)
            report.setReadOnly(True)
            layout.addWidget(report)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            buttons.rejected.connect(dialog.reject)
            heat = getattr(self.last_auto_meter,'map_image',None)
            if heat is not None:
                def display_map():
                    view = QDialog(dialog)
                    view.setWindowTitle('変化ヒートマップ（数字は変化を検出した回数）')
                    panel = QVBoxLayout(view)
                    label = QLabel()
                    label.setPixmap(pixmap(heat).scaled(int(area.width()*.85),int(area.height()*.8),
                        Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))
                    panel.addWidget(label)
                    view.exec()
                buttons.addButton('ヒートマップ',QDialogButtonBox.ButtonRole.ActionRole).clicked.connect(display_map)
            copy_button = buttons.addButton('結果をコピー',QDialogButtonBox.ButtonRole.ActionRole)
            copy_button.clicked.connect(lambda: QApplication.clipboard().setText(details))
            layout.addWidget(buttons)
            area = self.screen().availableGeometry()
            dialog.resize(min(660,int(area.width()*.9)),min(610,int(area.height()*.8)))
            dialog.exec()

    def auto_wait(self, state):
        if self.auto_meter is not None:
            self.auto_meter.wait(state)

    def wake_auto(self):
        # Recheck focus, the physical key and all existing guards on every wake.
        if self.zero_held and self.running:
            self.poll_pair_keys()

    def schedule_auto(self):
        if not self.zero_held or not self.running or self.pending_pair_click:
            return
        delay = 0
        if self.batch_slots:
            now = time.monotonic()
            interval = batch_interval(self.settings,self.batch_slots,self.session.slow_until,
                                      now,self.batch_source)
            delay = ceil(1000*max(0.,self.batch_started+interval-now))
        if not self.batch_wake.isActive() or self.batch_wake.remainingTime() > delay:
            self.batch_wake.start(delay)

    def poll_pair_keys(self):
        try:
            MainWindow._poll_pair_keys(self)
        finally:
            panel = getattr(self,'hud',None)
            if panel is not None and panel.held != self.zero_held:
                panel.held = self.zero_held
                panel.update()
                self.canvas.update()

    def _poll_pair_keys(self):
        from .capture import pressed_pair_numbers
        if self.source != 'live' or not self.running or not active(self.hwnd):
            if getattr(self,'hud',None) and self.hud.latched:
                self.hud.stop()
            if self.zero_held:
                self.session.run = 0
                self.combo.reset()
                self.sound('stop')
                self.log_event('オート停止',reason='対象が非アクティブ',reservation_cancelled=bool(self.reservation))
            if self.result is not None and self.zero_held:
                self.result.confirmed_chain = None
            self.reservation = None
            self.number_keys_down = None
            if self.zero_held:
                self.finish_auto_meter()
            self.zero_held = False
            self.prediction.started = None
            self.cancel_chain()
            self.end_fast_window()
            self.held_batch_result = None
            self.batch_slots = None
            return
        if getattr(self,'hud',None) and self.hud.latched and self.zero_held and self.autoplay.halted and not self.autoplay.ticket:
            self.hud.stop()
        down = hud.numbers(self,pressed_pair_numbers())
        new = down - self.number_keys_down if self.number_keys_down is not None else set()
        self.number_keys_down = down
        if down != {0}:
            if self.zero_held:
                self.sound('stop')
                self.session.run = 0
                self.log_event('オート停止',reason='0キー解除',reservation_cancelled=bool(self.reservation))
            if self.result is not None and self.zero_held:
                self.result.confirmed_chain = None
            self.reservation = None
            if self.zero_held:
                self.finish_auto_meter()
            self.zero_held = False
            self.prediction.started = None
            self.cancel_chain()
            self.end_fast_window()
            self.held_batch_result = None
            self.batch_slots = None
        elif 0 in new:
            self.chain_timing.last_sent = None
            self.stock_timing.reset()
            self.draft_control = projection.DraftThrottle()
            if isinstance(self.provider,AdaptiveCapture):
                self.capture_baseline = tuple(self.provider.counts)
                self.stream_baseline = self.provider.stream_stats()
                self.event_baseline = self.provider.events.copy()
            self.tray_retry = None
            self.zero_held = True
            if self.settings.debug_mode:
                self.auto_meter = AutoMeter()
                self.auto_meter.background = None
                self.auto_report.hide()
            self.autoplay.recent_pair = self.autoplay.tray_sample = None
            self.autoplay.projection = None
            self.autoplay.deferred_faces.clear()
            if not self.autoplay.ticket:
                self.autoplay.halted = False
                self.autoplay.moved = 0
                self.autoplay.stock_rescans = 0
            self.combo.reset()
            self.sound('start')
            self.log_event('オート開始')
        if self.attempts.pending:
            self.auto_wait('取得確認待ち')
            return
        if self.zero_held:
            if self.autoplay.quick_match and self.batch_slots and not self.pending_pair_click:
                self.auto_wait('取得確認待ち')
                now = time.monotonic()
                due = now >= self.stock_timing.next_stock
                if isinstance(self.provider,AdaptiveCapture) and predict_capture(self.settings):
                    ready = observations.stock_due(self.provider,self.hwnd,self.settings,
                                                   self.autoplay.quick_match,self.stock_timing,now)
                    if due != ready and isinstance(self.auto_meter,AutoMeter):
                        self.auto_meter.skip('WGC保有確認前倒し' if ready else 'WGC保有消去待ち')
                    due = ready
                if due:
                    self.safe(self.check_queued_stock)
                return
            if self.autoplay.ticket or self.autoplay.halted or self.pending_pair_click:
                if not self.pending_pair_click:
                    self.auto_wait('取得確認待ち' if self.autoplay.ticket else 'その他')
                return
            if (not self.batch_slots and self.settings.deeper_strategy and self.result is not None and self.planning_board is self.result
                    and not self.plan_stop.is_set()):
                self.auto_wait('先読み待ち')
                return
            if self.overlay.result is not self.held_batch_result:
                self.safe(self.start_pair_batch)
            if (self.batch_slots and not self.pending_pair_click and
                    (not self.settings.check_failure or (self.validated_frame and self.result is not None)) and
                    time.monotonic() - self.batch_started >= batch_interval(
                        self.settings,self.batch_slots,self.session.slow_until,time.monotonic(), self.batch_source)):
                if (hasattr(self.batch_slots[0][2],'require_empty') and self.chain_retry is None
                        and predict_capture(self.settings) and self.chain_timing.due() > time.monotonic()):
                    self.auto_wait('先読み待ち')
                    self.batch_wake.start(max(1,ceil(1000*(self.chain_timing.due()-time.monotonic()))))
                    return
                if self.tray_retry is not None and time.monotonic() < self.stock_timing.next_retry:
                    self.auto_wait('取得確認待ち')
                    return
                if (self.tray_retry is not None and self.tray_retry[0] is self.batch_slots[0]
                        and isinstance(self.provider,AdaptiveCapture) and self.retry_observation is not None):
                    stamp,previous,pair = self.retry_observation
                    if (observations.retry_blocked(self.provider,self.hwnd,self.settings,
                                                   self.batch_slots[0],self.retry_observation,time.monotonic())
                            or (pair == tuple(self.batch_slots[0][4]) and time.monotonic()-stamp < .115
                                and self.provider.unchanged_since(stamp,previous,self.hwnd,self.settings.roi,
                                                                  self.settings.ignored_regions))):
                        self.auto_wait('取得確認待ち')
                        if isinstance(self.auto_meter,AutoMeter):
                            self.auto_meter.skip('WGC変化なし・再取得省略')
                        return
                self.batch_wake.stop()
                self.auto_wait('その他')
                self.safe(self.run_pair_batch)
            elif self.batch_slots and not self.settings.check_failure:
                self.auto_wait('次ペア待ち')
                if not self.batch_wake.isActive():
                    self.schedule_auto()
            elif (not self.batch_slots and self.settings.auto_stock and self.validated_frame
                  and not self.busy and self.result and not self.result.pairs
                  and time.monotonic()-self.batch_started >= self.settings.batch_pair_interval):
                self.safe(self.send_stock_tile)
            return
        if len(new) == 1 and self.batch_slots is None:
            number = new.pop()
            if number:
                self.safe(lambda: self.take_displayed_pair(number))

    def send_stock_tile(self):
        from .capture import click_pair, pressed_pair_numbers
        board,auto = self.result,self.autoplay
        if (not self.running or self.source!='live' or not self.zero_held or self.busy
                or not self.validated_frame or self.pending_pair_click or self.attempts.pending
                or auto.ticket or auto.halted or auto.blocked or self.batch_slots
                or self.frame is None or not active(self.hwnd) or not self.last_debug
                or self.last_debug[1] is not board or board is not self.overlay.result):
            return
        tile = autoplay.stock_target(board,self.settings,auto.moved)
        if tile is None or autoplay.inside_tray(tile,self.settings,self.last_debug[0].shape):
            return
        auto.halted = True  # Any exception or rejected send must not repeat on the next poll.
        frame = take_frame(self.auto_meter,'保有へ移動前',self.provider.capture,self.hwnd,self.settings.roi)
        same_size = frame.client_size == self.frame.client_size
        if not same_size or not autoplay.unchanged(self.last_debug[0],frame.image,tile,self.settings):
            # No input sent. Discard stale advice and wait for a new stable scan.
            if same_size and auto.stock_rescans < 2:
                auto.stock_rescans += 1
                self.validated_frame = False
                self.gate.reset()
                self.key_snapshot = self.held_batch_result = None
                self.result = self.overlay.result = self.canvas.result = None
                self.overlay.update()
                self.canvas.update()
                self.status.setText('保有移動前の変化を検知。盤面を再認識しています…')
                auto.halted = False
                return
            self.status.setText('保有移動前に盤面が変わりました。0キーを離して再確認してください。')
            return
        x,y,w,h = tile.rect
        point = (int(frame.screen_rect[0]+x+w//2),int(frame.screen_rect[1]+y+h//2))
        if hud.numbers(self,pressed_pair_numbers())!={0} or not active(self.hwnd):
            return
        if not measured(self.auto_meter,'クリック送信',click_pair,self.hwnd,[point],int(self.overlay.winId())):
            self.status.setText('保有移動のクリックを送信できません。0キーを離してください。')
            return
        if isinstance(self.provider,AdaptiveCapture):
            self.provider.after_click = time.monotonic()
        auto.stock_rescans = 0
        auto.sent_stock(board,tile)
        auto.projection = projection.Projection(board,[tile],frame.image,self.settings.stock_capacity,time.monotonic())
        auto.halted = False
        self.log_event('保有移動を1枚送信',index=tile.index,pattern=tile.pattern)
        self.auto_wait('取得確認待ち')
        self.session.record(f'保有へ送信 #{tile.index} {tile.pattern}')
        self.batch_started = time.monotonic()
        self.generation += 1
        self.plan_stop.set()
        self.reservation = self.batch_slots = self.key_snapshot = None
        self.held_batch_result = self.result = self.overlay.result = self.canvas.result = None
        self.validated_frame = False
        self.gate.reset()
        self.overlay.update()
        self.canvas.update()
        self.status.setText('保有マスへの移動を確認中…')

    def cancel_chain(self):
        if self.chain_stop is None:
            return
        self.chain_stop.set()
        self.chain_stop = None
        self.chain_retry = None
        if self.batch_slots:
            self.batch_slots[:] = [e for e in self.batch_slots if not hasattr(e[2],'require_empty')]

    def prepare_chain(self, reference, image, board, selected):
        s = self.settings
        if (self.chain_stop is not None or not self.zero_held or not s.parallel_chain
                or not s.lookahead or not s.reserve_chain or s.check_failure or self.autoplay.blocked
                or self.batch_slots is None or hasattr(board,'require_empty')
                or any(e[1] is not reference or any(t.visual.get('stock') for t in e[0])
                       for e in self.batch_slots)):
            return
        prefix = [selected] + [e[4] for e in self.batch_slots]
        self.chain_stop = Event()
        job = ContinuationJob(self.chain_stop,copy.deepcopy(board),prefix,reference,image,
                              copy.deepcopy(s))
        job.signals.done.connect(self.chain_ready)
        self.plan_pool.start(job)

    def chain_ready(self, token, stop, payload):
        if stop is not self.chain_stop or stop.is_set():
            return
        entries,error = payload
        if error:
            self.log_event('並行照合を中止',reason=error)
        if (not entries or not self.running or not self.zero_held or self.batch_slots is None
                or self.autoplay.ticket or self.autoplay.halted or self.autoplay.blocked):
            return
        self.batch_slots.extend(entries)
        self.schedule_auto()
        self.log_event('連続予約を追加',pairs=[e[4] for e in entries])

    def start_pair_batch(self):
        result = self.overlay.result
        source = self.key_snapshot or self.last_debug
        if (not result or not source or source[1] is not result or self.frame is None
                or not (self.validated_frame or self.key_snapshot)):
            return
        self.cancel_chain()
        self.held_batch_result = result
        slots = displayed_slots(result, self.canvas.pair, self.settings.pair_count)
        if self.batch_slots is None:
            self.batch_slots = []
        # A promoted reservation belongs only to the recognition that confirmed it.
        self.batch_slots[:] = [entry for entry in self.batch_slots
                               if not getattr(entry[2], 'reserved_move', False)]
        snapshot = copy.deepcopy(result)
        tiles = {t.index: t for t in snapshot.tiles}
        confirmed = getattr(result,'confirmed_chain',None)
        if confirmed and self.settings.lookahead and self.settings.reserve_chain:
            result.confirmed_chain = None
            faces = tuple(tiles[i] for i in confirmed)
            self.batch_slots[:] = [entry for entry in self.batch_slots
                                   if not any(same_queue_tile(t,q) for t in entry[0] for q in faces)]
            promoted = copy.copy(snapshot)
            promoted.reserved_move = True
            self.batch_slots.insert(0,(faces,source[0],promoted,slots,confirmed))
        ordered = [pair for _, pair in sorted(slots.items())]
        for pair in ordered + list(snapshot.pairs):
            if confirmed and set(pair).intersection(confirmed):
                continue
            faces = tuple(tiles[i] for i in pair)
            if any(all(any(same_queue_tile(t, q) for q in queued) for t in faces)
                   for queued, *_ in self.batch_slots):
                continue
            self.batch_slots.append((faces, source[0], snapshot, slots, pair))

    def check_queued_stock(self):
        auto = self.autoplay
        started,reference,board,taken,partner = auto.quick_match
        if time.monotonic()-started >= .8:
            auto.quick_match = None
            self.log_event('保有ペアの消去を全体認識で確認')
            self.batch_slots = None
            self.gate.reset()
            return
        request = time.monotonic()
        current = take_frame(self.auto_meter,'保有マス確認',self.provider.capture,self.hwnd,self.settings.roi)
        acquired = time.perf_counter()
        if self.frame is None or current.client_size!=self.frame.client_size:
            auto.quick_match = None
            self.batch_slots = None
            return
        positions = autoplay.remaining_stock(reference,current.image,self.settings,board,taken,partner)
        if positions is None:
            if predict_capture(self.settings):
                self.stock_timing.miss(time.monotonic(),started)
            if isinstance(self.auto_meter,AutoMeter):
                self.auto_meter.retry('保有ペアの消去未確認')
            return
        if predict_capture(self.settings):
            self.stock_timing.success(started,request)
        self.batch_slots = autoplay.refresh_queue(self.batch_slots,reference,current.image,
                                                  self.settings,partner,positions)
        auto.quick_match = auto.ticket = None
        auto.projection = None
        auto.moved = 0
        auto.cleared = True
        self.reservation = None
        self.log_event('保有ペアの消去を領域内で確認',remaining=len(self.batch_slots))
        self.session.record('保有ペア消去・連続取得を継続')
        self.session.disappeared += 1
        if isinstance(getattr(self,'hud',None),hud.Dashboard) and self.hud.stats.pending:
            self.hud.stats.confirm(self.hud.stats.pending.pop())
        if self.session.pending:
            self.session.pending.pop()
        if self.combo.pending:
            # Already verified locally. No patches left for Combo.resolve to check.
            self.combo.pending[-1] = []
        if self.settings.auto_recover and auto.pending:
            auto.pending.pop()

        self.resume_after_stock(current,acquired)

    def resume_after_stock(self,current,acquired):
        now = time.monotonic()
        if (self.zero_held and self.running and self.batch_slots and not self.settings.check_failure
                and not self.pending_pair_click and not self.autoplay.halted and not self.autoplay.ticket
                and not self.attempts.pending and self.overlay.result is self.held_batch_result
                and now-self.batch_started >= batch_interval(
                    self.settings,self.batch_slots,self.session.slow_until,now,self.batch_source)
                and time.perf_counter()-acquired <= .008):
            self.batch_wake.stop()
            self.auto_wait('その他')
            self.run_pair_batch(verified=(current,acquired))
        else:
            self.schedule_auto()

    def find_alternate(self, blocked):
        image = self.autoplay.tray_sample
        if (self.settings.check_failure or not self.settings.parallel_chain
                or not self.settings.lookahead or not self.settings.reserve_chain
                or not self.zero_held or image is None or len(self.batch_slots)<2
                or self.chain_stop is not None or self.plan_pool.activeThreadCount()
                or not any(t.visual.get('stock') for t in blocked[0])):
            return
        job = AlternateJob(self.generation,blocked,self.batch_slots[1:],image,self.settings)
        job.signals.done.connect(self.alternate_ready)
        job.signals.failed.connect(self.alternate_failed)
        self.plan_pool.start(job)

    def alternate_failed(self, token, reason):
        if token == self.generation:
            self.log_event('別ペアの探索を中止',reason=reason)

    def alternate_ready(self, token, blocked, candidate):
        if (token != self.generation or not self.running or not self.zero_held
                or self.pending_pair_click or self.autoplay.halted or self.autoplay.ticket
                or self.chain_stop is not None or not self.batch_slots
                or self.batch_slots[0] is not blocked or self.tray_retry is None
                or self.tray_retry[0] is not blocked or not active(self.hwnd)):
            return
        for i,entry in enumerate(self.batch_slots):
            if entry is candidate and i:
                # Only change the order. Dispatch still captures and checks both tiles.
                self.batch_slots.insert(0,self.batch_slots.pop(i))
                self.tray_retry = None
                self.stock_timing.resumed()
                self.log_event('保有待ち中に別ペアを優先',pair=entry[4])
                if isinstance(self.auto_meter,AutoMeter):
                    self.auto_meter.skip('別ペアを優先')
                self.schedule_auto()
                return

    def run_pair_batch(self, verified=None):
        from .capture import pressed_pair_numbers
        if hud.numbers(self,pressed_pair_numbers()) != {0}:
            return
        entry = self.batch_slots.pop(0)
        _, reference, result, slots, pair = entry
        self.log_event('キューから選択',pair=pair,remaining=len(self.batch_slots),
                       source=getattr(result,'timeline_id',None),reserved=getattr(result,'reserved_move',False))
        outcome = self.click_snapshot_pair(reference, result, slots, pair, automatic=True,
                                           **(dict(verified=verified) if verified else {}))
        if hasattr(result,'require_empty') and not outcome:
            self.cancel_chain()
            self.gate.reset()
            return
        if not outcome or outcome is autoplay.RETRY_FACE:
            self.cancel_chain()
        if outcome is autoplay.RETRY_FACE:
            key = (id(reference),tuple(pair))
            if key not in self.autoplay.deferred_faces:
                if isinstance(self.auto_meter,AutoMeter):
                    self.auto_meter.retry('牌面不一致で後回し')
                self.autoplay.deferred_faces.add(key)
                self.batch_slots.append(entry)
                self.log_event('牌面を後で再確認',pair=pair)
        if outcome is autoplay.RETRY_TRAY:
            self.auto_wait('取得確認待ち')
            now = time.monotonic()
            if self.tray_retry is None or self.tray_retry[0] is not entry:
                self.tray_retry = (entry,now)
            if now-self.tray_retry[1] < .8:
                deadline = self.tray_retry[1]+.8
                if hasattr(result,'require_empty') and isinstance(self.chain_retry,(int,float)):
                    deadline = min(deadline,self.chain_retry+.30)
                if predict_capture(self.settings):
                    self.stock_timing.defer(now,deadline)
                    if hasattr(result,'require_empty'):
                        # Avoid polling the same still-occupied slot at every key tick.
                        gap = {'消去位置が空いていない':.040,'保有領域の変化':.030}.get(
                            getattr(self,'chain_issue',None),.016)
                        self.stock_timing.next_retry = min(deadline,max(self.stock_timing.next_retry,now+gap))
                self.batch_slots.insert(0,entry)
                if self.tray_retry[1] == now:
                    self.find_alternate(entry)
                return
            # A persistent change invalidates capacity and stock coordinates.
            self.cancel_chain()
            self.log_event('保有状態の変化が継続・再認識')
            self.batch_slots = self.key_snapshot = self.held_batch_result = None
            self.validated_frame = False
            self.gate.reset()
        self.tray_retry = None
        self.stock_timing.resumed()

    def take_displayed_pair(self, number):
        if self.pending_pair_click or not self.running or not active(self.hwnd) or self.frame is None:
            return
        if self.key_snapshot is not None:
            reference, result = self.key_snapshot
        else:
            result = self.result
            if not self.validated_frame or result is None or not self.last_debug or self.last_debug[1] is not result:
                return
            reference = self.last_debug[0]
        if self.overlay.result is not result:
            return
        slots = displayed_slots(result, self.canvas.pair, self.settings.pair_count)
        selected = slots.get(number-1)
        if selected is None:
            return
        return self.click_snapshot_pair(reference, result, slots, selected)

    def click_snapshot_pair(self, reference, result, slots, selected, automatic=False, verified=None):
        from .capture import click_pair
        if self.autoplay.ticket or self.frame is None or self.pending_pair_click or not self.running or not active(self.hwnd):
            return
        if self.attempts.pending:
            return
        promoted = getattr(result,'reserved_move',False)
        if self.settings.check_failure or promoted:
            if self.result is None or not self.validated_frame:
                return
            # Recheck the queue against the latest stable recognition.
            lookup = {t.index:t for t in self.result.tiles}
            previous = {t.index:t for t in result.tiles}
            valid = getattr(self.result, 'candidate_pairs', self.result.pairs)
            current = next((pair for pair in valid if all(
                any(same_queue_tile(previous[i], lookup[j]) for j in pair)
                for i in selected)), None)
            if current is None or not self.last_debug or self.last_debug[1] is not self.result:
                return
            if promoted and reference is not self.last_debug[0]:
                return
            selected = current
            reference, result = self.last_debug[:2]
        targets = autoplay.click_targets(result,selected,self.settings,reference.shape)
        if not targets:
            self.log_event('クリック中止',reason='保有領域内または空き不足')
            return
        request_time = time.monotonic()
        if automatic and verified and time.perf_counter()-verified[1] <= .008:
            frame = verified[0]
            if isinstance(self.auto_meter,AutoMeter):
                self.auto_meter.skip('保有確認画像の再利用')
        else:
            purpose = '先読み候補' if promoted or hasattr(result,'require_empty') else '1枚目直前'
            if automatic and (self.tray_retry is not None or
                              (id(reference),tuple(selected)) in self.autoplay.deferred_faces):
                purpose = '再試行'
            frame = take_frame(self.auto_meter,purpose,self.provider.capture,self.hwnd,self.settings.roi)
        if frame.client_size != self.frame.client_size or reference.shape != frame.image.shape:
            return
        fast_tray = False
        prior = self.autoplay.projection
        if (automatic and self.zero_held and len(targets)==2 and self.settings.stock_regions
                and predict_capture(self.settings) and self.settings.parallel_chain
                and isinstance(prior,projection.Projection)
                and not autoplay.stock_unchanged(reference,frame.image,self.settings)
                and prior.allowed(result,selected,reference,frame.image,self.settings,time.monotonic())):
            fast_tray = projection.clear_slots(reference,frame.image,self.settings,result.tiles)
            if fast_tray and isinstance(self.auto_meter,AutoMeter):
                self.auto_meter.skip('保有予測・空き枠の色演出を確認')
            if not fast_tray and prior.sample is not None:
                fast_tray = projection.moving_tray(reference,frame.image,self.settings,
                                                   result.tiles,prior.sample)
        if (not fast_tray and automatic and self.zero_held and len(targets)==2
                and self.settings.stock_regions and not self.settings.check_failure
                and any(t.visual.get("stock") for t in result.tiles)
                and not autoplay.stock_unchanged(reference,frame.image,self.settings)
                and autoplay.tracked_tray(reference,frame.image,self.settings,result,selected)):
            fast_tray = True
            if isinstance(self.auto_meter,AutoMeter):
                self.auto_meter.skip('保有位置追跡・照合成功')
        if hasattr(result,'require_empty'):
            if not automatic or not self.zero_held or self.chain_stop is None:
                return
            issue = (continuation.face_issue(reference,frame.image,result,selected) if fast_tray
                     else continuation.verification_issue(reference,frame.image,result,selected,self.settings))
            if issue:
                self.chain_issue = issue
                self.retry_observation = (time.monotonic(),frame.image,tuple(selected))
                if issue == '保有領域の変化' and isinstance(prior,projection.Projection):
                    prior.sample = frame.image
                now = time.monotonic()
                if self.chain_retry is None:
                    self.chain_retry = now
                if now-self.chain_retry < .30:
                    if isinstance(self.auto_meter,AutoMeter):
                        self.auto_meter.retry('先読み：'+issue)
                    return autoplay.RETRY_TRAY
                self.log_event('予測と画面が一致せず通常認識へ',pair=selected)
                return
            if predict_capture(self.settings):
                self.chain_timing.confirmed(request_time,self.chain_retry is not None)
            self.chain_retry = None

        if fast_tray:
            self.autoplay.tray_sample = frame.image
            if isinstance(self.auto_meter,AutoMeter):
                self.auto_meter.skip('保有予測で連続照合')
        elif not autoplay.same_tray(reference,frame.image,self.settings,result.tiles):
            auto = self.autoplay
            recent = auto.recent_pair
            transient = (automatic and len(targets)==2 and not self.settings.check_failure
                         and recent is not None and recent[0] is reference
                         and time.monotonic()-recent[1] < .75
                         and autoplay.transient_tray(reference,frame.image,self.settings,
                                                     result.tiles,auto.tray_sample))
            if not transient:
                if automatic:
                    if self.tray_retry is None and self.recording():
                        self.timeline.add(frame.image,None,self.settings,'保有変化で待機',pair=selected)
                    if isinstance(self.auto_meter,AutoMeter):
                        self.auto_meter.retry('保有領域の変化')
                    auto.tray_sample = frame.image
                    self.retry_observation = (time.monotonic(),frame.image,tuple(selected))
                    if isinstance(prior,projection.Projection):
                        prior.sample = frame.image
                self.log_event('保有状態の再確認' if automatic else 'クリック中止',reason='保有領域に変化',pair=selected)
                return autoplay.RETRY_TRAY if automatic else None
            self.log_event('取得演出中の盤面ペアを継続',pair=selected)
            # Keep the last moving frame for the next queued pair as well.
            auto.tray_sample = frame.image
        else:
            self.autoplay.tray_sample = None
        tiles = {t.index: t for t in result.tiles}
        centers = []
        for index in selected:
            x,y,w,h = map(round,tiles[index].rect)
            if not same_face_detail(reference[y:y+h,x:x+w], frame.image[y:y+h,x:x+w]):
                self.log_event('クリック中止',reason='取得直前の牌面不一致',index=index)
                if automatic and not promoted and len(targets)==2 and not self.settings.check_failure:
                    if self.recording():
                        self.timeline.add(frame.image,None,self.settings,'牌面不一致',pair=selected,index=index)
                    return autoplay.RETRY_FACE
                return
            if index in targets:
                centers.append((frame.screen_rect[0]+x+w//2, frame.screen_rect[1]+y+h//2))
        if automatic:
            if len(targets) == 2:
                self.prepare_chain(reference,frame.image,result,selected)
            else:
                self.cancel_chain()
            self.batch_source = result
            self.batch_started = time.monotonic()
            self.generation += 1
        if self.recording():
            self.timeline.add(frame.image,None,self.settings,'クリック直前',pair=selected,
                source=getattr(result,'timeline_id',None),automatic=automatic,
                centers=[[x-frame.screen_rect[0],y-frame.screen_rect[1]] for x,y in centers],
                patterns=[tiles[i].pattern for i in selected])
        if self.settings.target_effect:
            self.overlay.begin_target([tiles[i].rect for i in selected if i in targets])
            if not self.overlay.isVisible():
                self.overlay.place(frame.screen_rect)
        trace = automatic and self.settings.auto_pair_trace
        if trace:
            offset = next((k for k,p in slots.items() if set(p) == set(selected)), 0)
            color = getattr(result, 'preview_colors', {}).get(selected, offset)
            self.overlay.begin_trace([tiles[i].rect for i in selected], PAIR_COLORS[color % len(PAIR_COLORS)])
            if not self.overlay.isVisible():
                self.overlay.place(frame.screen_rect)

        submission_meter = self.auto_meter
        def completed():
            if isinstance(self.provider,AdaptiveCapture):
                self.provider.after_click = time.monotonic()
            self.retry_observation = None
            if automatic and self.zero_held:
                self.chain_timing.last_sent = time.monotonic()
                if self.settings.stock_regions:
                    self.autoplay.projection = projection.Projection(
                        result,[tiles[i] for i in targets],reference,self.settings.stock_capacity,
                        self.chain_timing.last_sent,self.autoplay.projection)
            self.autoplay.recent_pair = (reference,time.monotonic()) if automatic and len(targets)==2 else None
            self.autoplay.moved = 0
            if automatic and self.settings.auto_recover:
                self.autoplay.sent_pair(frame.image,[tiles[i] for i in selected])
            if self.settings.debug_mode and self.settings.collect_success:
                sample = success.snapshot(frame.image,result,[tiles[i] for i in selected],automatic)
                if sample:
                    self.success_pending.append(sample)
            if automatic and isinstance(submission_meter,AutoMeter) and submission_meter is self.auto_meter:
                submission_meter.sent += 1
            self.session.submit(automatic,[tiles[i] for i in selected], result)
            if (isinstance(getattr(self,'hud',None),hud.Dashboard) and self.settings.hud_enabled
                    and ('heat' in self.settings.hud_charts or 'eta' in self.settings.hud_charts)):
                self.hud.stats.submit([tiles[i] for i in selected],frame.image.shape,automatic,time.monotonic())
            level = 0
            if automatic and self.zero_held and self.settings.sound_enabled:
                if self.settings.rising_pitch:
                    level = self.combo.count + len(self.combo.pending)
                if self.settings.sound_combo or self.settings.rising_pitch:
                    self.combo.submit([tiles[i] for i in selected],frame.image)
            else:
                self.combo.reset()
            self.sound('pair', level)
            self.log_event('保有ペアの盤面1枚を送信' if len(targets)==1 else '2枚のクリック送信完了',
                           pair=selected,automatic=automatic)
            if self.recording():
                self.timeline.submitted([tiles[i] for i in selected])
            self.plan_stop.set()
            if self.reservation:
                self.log_event('予約解除',reason='再認識前に次の組を取得')
            self.reservation = None
            if automatic and self.zero_held and self.settings.lookahead and self.settings.reserve_chain:
                self.reservation = planner.reserve(result,selected)
                if self.reservation:
                    self.log_event('次のペアを仮予約',faces=self.reservation[1])
            if trace:
                self.overlay.fade_trace()
            if len(targets)==1:
                partner = next(tiles[i] for i in selected if i not in targets)
                self.autoplay.sent_stock(result,tiles[targets[0]],partner)
                if automatic and self.batch_slots and not self.settings.check_failure:
                    self.autoplay.quick_match = (time.monotonic(),reference,result,tiles[targets[0]],partner)
                    self.stock_timing.begin(self.autoplay.quick_match[0],predict_capture(self.settings))
                else:
                    self.batch_slots = None
                self.reservation = None
            self.finish_pair_click(reference, result, slots, selected, frame.image)
            if automatic:
                sent_tiles = [tiles[i] for i in targets]
                self.start_fast_window(frame.image, sent_tiles)
                self.local_check = (settling.LocalCheck(self.generation,time.monotonic(),frame.image,sent_tiles)
                                    if self.zero_held else None)
                if self.local_check is not None and len(sent_tiles)==2:
                    self.local_check.scene = settling.Scene(frame.image,result.tiles)
                self.schedule_prefetch()
                if self.batch_slots and not self.settings.check_failure and not self.autoplay.ticket:
                    self.auto_wait('次ペア待ち')
                    self.schedule_auto()
                else:
                    self.auto_wait('取得確認待ち' if self.autoplay.ticket or self.settings.check_failure else '盤面安定待ち')

        delay_ms = round(self.settings.pair_click_interval * 1000)
        if delay_ms and len(targets)==2:
            if not measured(self.auto_meter,'クリック送信',click_pair,self.hwnd, centers[:1], int(self.overlay.winId())):
                self.log_event('1枚目のクリック送信失敗')
                if trace:
                    self.overlay.clear_trace()
                return
            if isinstance(self.provider,AdaptiveCapture):
                self.provider.after_click = time.monotonic()
            sent_at = time.perf_counter()
            self.log_event('1枚目のクリック送信',index=selected[0])
            self.pending_pair_click = True
            self.auto_wait('2枚目待ち')
            token, hwnd = self.generation, self.hwnd
            x,y,w,h = map(round, tiles[selected[1]].rect)

            def finish_second():
                if token != self.generation:
                    return
                self.pending_pair_click = False
                self.auto_wait('その他')
                if not self.running or self.hwnd != hwnd or not active(hwnd):
                    self.log_event('2枚目を中止',reason='対象が非アクティブ')
                    return
                partial = isinstance(self.provider,PrintWindowCapture)
                expected = reference[y:y+h,x:x+w]
                if partial:
                    latest = take_frame(self.auto_meter,'2枚目直前（部分）',self.provider.capture_tile,
                                        hwnd,self.settings.roi,(x,y,w,h))
                else:
                    latest = take_frame(self.auto_meter,'2枚目直前',self.provider.capture,hwnd,self.settings.roi)
                if latest.client_size != frame.client_size or latest.image.shape != (
                        expected.shape if partial else reference.shape):
                    self.log_event('2枚目を中止',reason='盤面サイズ変更')
                    return
                if not same_face_detail(expected, latest.image if partial else latest.image[y:y+h,x:x+w]):
                    self.log_event('2枚目を中止',reason='牌面不一致',index=selected[1])
                    return
                center = (latest.screen_rect[0]+(0 if partial else x)+w//2,
                          latest.screen_rect[1]+(0 if partial else y)+h//2)
                if measured(self.auto_meter,'クリック送信',click_pair,hwnd, [center], int(self.overlay.winId())):
                    completed()
                else:
                    self.log_event('2枚目のクリック送信失敗')

            def finish():
                if token == self.generation and isinstance(submission_meter,AutoMeter):
                    submission_meter.second(delay_ms/1000,time.perf_counter()-sent_at)
                try:
                    finish_second()
                finally:
                    if automatic and token == self.generation and not self.pending_pair_click:
                        # A single click may have filled a slot. Require a fresh scan.
                        self.cancel_chain()
                        self.autoplay.recent_pair = None
                        self.batch_slots = self.key_snapshot = None
                        self.validated_frame = False
                        self.gate.reset()
                        self.log_event('2枚目未送信のため再認識')
                    if trace and token == self.generation:
                        self.overlay.clear_trace()

            # A dedicated precise timer cannot fire before the requested interval.
            wake = QTimer(self)
            wake.setTimerType(Qt.TimerType.PreciseTimer)
            wake.setSingleShot(True)
            def on_timeout():
                remaining = delay_ms-1000*(time.perf_counter()-sent_at)
                if remaining > 0:
                    wake.start(ceil(remaining))
                    return
                wake.deleteLater()
                self.safe(finish)

            wake.timeout.connect(on_timeout)
            wake.start(max(0,ceil(delay_ms-1000*(time.perf_counter()-sent_at))))
            return True
        if measured(self.auto_meter,'クリック送信',click_pair,self.hwnd, centers, int(self.overlay.winId())):
            completed()
            return True
        self.log_event('ペアのクリック送信失敗')
        if trace:
            self.overlay.clear_trace()

    def finish_pair_click(self, reference, result, slots, selected, before=None):
        if self.settings.check_failure:
            self.attempts.begin(reference if before is None else before, result, selected,
                                time.monotonic(), self.settings)
        consumed = [t for t in result.tiles if t.index in selected]
        if self.batch_slots is not None:
            self.batch_slots[:] = [entry for entry in self.batch_slots
                                   if not any(same_queue_tile(t, used) for t in entry[0] for used in consumed)]
        source = self.key_snapshot or self.last_debug
        if source and source[1] is self.overlay.result:
            reference, result = source[:2]
            slots = displayed_slots(result, self.canvas.pair, self.settings.pair_count)
        lookup = {tile.index: tile for tile in result.tiles}
        remaining = {slot: pair for slot, pair in slots.items()
                     if not any(same_queue_tile(lookup[i], used) for i in pair for used in consumed)}
        preview = Result(result.tiles, list(remaining.values()))
        preview.pinned_slots = remaining
        self.key_snapshot = (reference, preview)
        self.generation += 1
        self.gate.reset()
        self.preview_deadline = 0.
        self.validated_frame = False
        self.result = None
        self.canvas.notice.phase = 'idle'
        self.overlay.result = self.canvas.result = preview
        self.canvas.update()
        self.overlay.update()
        self.table.setRowCount(0)
        self.held_batch_result = preview

    def next_pair(self):
        if self.result and self.result.pairs:
            if hasattr(self.result, 'pinned_slots'):
                del self.result.pinned_slots
                self.canvas.pair = -self.settings.pair_count
            next_start = self.canvas.pair + self.settings.pair_count
            self.canvas.pair = next_start if next_start < len(self.result.pairs) else 0
            self.display_options()
            self.status.setText(f'ペア候補 {self.canvas.pair+1}〜{min(len(self.result.pairs), self.canvas.pair+self.settings.pair_count)} / {len(self.result.pairs)}組')

    def read_table(self):
        self.ensure_table()
        if not self.result:
            raise ValueError('認識結果がありません')
        tiles = []
        for row in range(self.table.rowCount()):
            value = lambda col: self.table.item(row, col).text().strip()
            rect = tuple(float(value(c)) for c in (1, 2, 3, 4))
            x, y, w, h = rect
            if min(x, y) < 0 or min(w, h) < 8 or x+w > self.image.shape[1]+1 or y+h > self.image.shape[0]+1:
                raise ValueError(f'{row+1}行: 牌の矩形が画像範囲外です')
            level = None if value(9) in ('', '?') else int(value(9))
            if level is not None and not 0 <= level <= 30:
                raise ValueError('段数は0〜30、または ? を指定してください')
            pattern = value(5)
            tile = Tile(int(value(0)), rect, None if pattern in ('', '?') else pattern,
                        float(value(6)), board_x=float(value(7)), board_y=float(value(8)), level=level)
            previous = next((t for t in self.result.tiles if t.index == tile.index), None)
            if previous:
                tile.runner_up = previous.runner_up
                tile.access_confirmed = previous.access_confirmed
                tile.auto_access = previous.auto_access
                tile.auto_reason = previous.auto_reason
                tile.visual = copy.deepcopy(previous.visual)
            if not all(__import__('math').isfinite(v) for v in (*rect, tile.board_x, tile.board_y)):
                raise ValueError('座標は有限の数値を指定してください')
            tiles.append(tile)
        return tiles

    def reproject(self):
        tiles = self.read_table()
        for tile in tiles:
            project(tile, self.settings)
        self.result.tiles = tiles
        evaluate(self.result, self.settings)
        self.overlay.hide()
        self.show_result()

    def certify(self):
        tiles = self.read_table()
        self.generation += 1  # reject any earlier recognition job
        self.result.tiles = tiles
        groups = Recognizer(self.settings, self.base).groups
        evaluate(self.result, self.settings, groups, certified=True)
        if self.source == 'live' and self.frame:
            self.running = True
            self.validated_frame = False
            self.gate.reset()
            for _ in range(self.settings.stable_frames):
                self.gate.push(self.image)
        self.show_result()

    def confirm_accessibility(self):
        self.set_accessibility(True)

    def clear_accessibility(self):
        self.set_accessibility(False)

    def set_accessibility(self, confirmed):
        if self.busy:
            raise ValueError('画像処理の完了後に操作してください')
        if not self.result:
            raise ValueError('認識結果がありません')
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not rows:
            raise ValueError('画像の牌をクリック、または表の行を選択してください')
        self.generation += 1
        tiles = self.read_table()
        for row in rows:
            tiles[row].access_confirmed = confirmed
        self.result.tiles = tiles
        groups = Recognizer(self.settings, self.base).groups
        evaluate(self.result, self.settings, groups, certified=False)
        self.show_result()
        if self.source == 'live' and self.frame:
            self.start()

    def table_changed(self, item):
        self.canvas.notice.phase = 'idle'
        # A table edit invalidates published hints immediately, before Apply.
        self.running = False
        self.generation += 1
        self.overlay.hide()
        self.overlay.result = None
        self.validated_frame = False
        if self.result:
            for tile in self.result.tiles:
                tile.access_confirmed = False
                tile.auto_access, tile.auto_reason, tile.visual = 'unknown', '', {}
            self.result.candidate_pairs = []
            self.result.pairs = []
            self.result.certified = False
            self.canvas.update()
            self.pair_banner.setText('ペア線：表を編集したため、前の空き確認を解除しました。修正後に再確認してください。')

    def delete_tile(self):
        if not self.result:
            return
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for row in rows:
            self.table.removeRow(row)
        self.result.tiles = self.read_table()
        evaluate(self.result, self.settings)
        self.overlay.hide()
        self.show_result()

    def selection(self, rect):
        self.safe(lambda: self.handle_selection(rect))

    def handle_selection(self, rect):
        if self.busy:
            raise ValueError('画像処理の完了後に操作してください')
        x, y, w, h = rect
        if not self.selecting_region:
            return
        self.canvas.region_drag = False
        if self.selecting_region in ('ignored_regions', 'stock_regions'):
            height, width = self.image.shape[:2]
            getattr(self.settings, self.selecting_region).append([x/width,y/height,w/width,h/height])
            self.selecting_region = False
            self.settings.save(self.config_path)
            self.reload_zones()
            self.recognize()
        else:
            self.pause()
            self.selecting_region = False
            height, width = self.image.shape[:2]
            if self.source == 'live':
                old_x, old_y, old_w, old_h = self.settings.roi
                self.settings.roi = [old_x+x/width*old_w, old_y+y/height*old_h,
                                     w/width*old_w, h/height*old_h]
                self.settings.save(self.config_path)
            self.image = self.image[y:y+h, x:x+w].copy()
            self.frame = None
            self.canvas.set_image(self.image)
            self.recognize()

    def add_template_file(self):
        path, _ = QFileDialog.getOpenFileName(self, '牌表面全体の見本', '', '画像 (*.png *.jpg *.jpeg *.bmp *.webp)')
        if path:
            self.register_template(read_image(path))

    def register_template(self, image, suggested_id=''):
        if self.busy:
            raise ValueError('画像処理の完了後に登録してください')
        self.pause()
        image = image.copy()
        dialog = QDialog(self)
        dialog.setWindowTitle('選んだ牌の柄を見本に登録')
        dialog.resize(520, 440)
        layout = QVBoxLayout(dialog)
        preview = QLabel()
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview.setPixmap(pixmap(image).scaled(220, 240, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        layout.addWidget(preview)
        explanation = QLabel(f'切り出し範囲: {image.shape[1]}×{image.shape[0]}px\n牌の表面全体が入り、隣の牌や隠れた柄が混ざっていないことを確認してください。\n既存の柄IDを選ぶと、同じ柄の追加見本として登録します。')
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        form = QFormLayout()
        layout.addLayout(form)
        ids = QComboBox()
        ids.setObjectName('template_pattern')
        ids.setEditable(True)
        ids.addItems(sorted({t['id'] for t in self.settings.templates}))
        ids.setCurrentIndex(-1)
        ids.setEditText(suggested_id)
        ids.lineEdit().setPlaceholderText('例: 南、二索、tile_01')
        group_field = QLineEdit()
        group_field.setObjectName('template_group')
        group_field.setPlaceholderText('通常は柄IDと同じ。花牌は flower など')
        form.addRow('柄名 / ID', ids)
        form.addRow('ペア判定グループ', group_field)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        save_button = buttons.button(QDialogButtonBox.StandardButton.Save)
        save_button.setText('登録して柄を再認識')
        def update_group(text):
            pattern = text.strip()
            existing = next((t.get('group') or pattern for t in self.settings.templates if t['id'] == pattern), pattern)
            group_field.setText(existing)
            save_button.setEnabled(bool(pattern))
        ids.currentTextChanged.connect(update_group)
        update_group(suggested_id)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if not dialog.exec():
            return
        pattern = ids.currentText().strip()
        group = group_field.text().strip() or pattern
        if not pattern:
            return
        directory = self.base / 'templates'
        directory.mkdir(exist_ok=True)
        path = directory / (uuid.uuid4().hex + '.png')
        write_image(path, image)
        candidate = copy.deepcopy(self.settings)
        candidate.templates.append({'id': pattern, 'group': group, 'path': 'templates/'+path.name})
        recognizer = Recognizer(candidate, self.base)
        candidate.save(self.config_path)
        self.settings = candidate
        self.gate = StabilityGate(candidate)
        if self.result is not None and self.image is not None:
            # Keep all detected rectangles and manual geometry so users can
            # register several tiles in succession without losing their place.
            started = time.perf_counter()
            for tile in self.result.tiles:
                x, y, w, h = (round(v) for v in tile.rect)
                tile.pattern, tile.confidence, tile.runner_up = recognizer.classify(self.image[y:y+h, x:x+w])
            if candidate.auto_pairs and not candidate.flat_board:
                from .visual_access import infer_accessibility
                infer_accessibility(self.image, self.result.tiles, candidate)
            evaluate(self.result, candidate, recognizer.groups, certified=candidate.flat_board)
            self.result.elapsed_ms = (time.perf_counter()-started)*1000
            self.show_result()
            self.status.setText(f'見本「{pattern}」を保存し、柄を再認識しました。 ' + self.status.text())
        elif self.image is not None:
            self.submit_analysis()
        else:
            self.status.setText(f'見本「{pattern}」を保存しました。ゲーム画像を開いてください。')

    def guess_size(self):
        if self.image is None:
            return
        size = infer_size(self.image)
        if size is None:
            raise ValueError('明るい矩形を検出できません。設定でサイズを指定してください')
        self.settings.tile_width, self.settings.tile_height = size
        self.settings.save(self.config_path)
        self.status.setText(f'牌サイズの推定: {size[0]:.1f} × {size[1]:.1f}px。設定から修正できます。再認識してください。')
        self.invalidate(True)

    def debug_directory(self):
        from .paths import debug_dir
        return debug_dir(self.base)

    def timeline_saved(self, number, path, unused):
        self.timeline_busy = False
        self.status.setText(f'時系列の保存完了　{path / "index.html"}')

    def timeline_error(self, number, message):
        self.timeline_busy = False
        self.status.setText(f'通常の画像とJSONは保存済みです。時系列{number}の保存に失敗しました。{message}')

    def quick_debug(self):
        from tempfile import TemporaryDirectory
        image, result, pair, count = self.canvas.review_snapshot or (
            self.canvas.image, self.canvas.result, self.canvas.pair, self.canvas.pair_count)
        if image is None:
            self.status.setText('保存する盤面画像がありません。先に画像を取得してください。')
            return
        recording = self.recording()
        if recording and self.timeline_busy:
            self.status.setText('前の時系列を保存中です。完了後にもう一度押してください。')
            return
        if self.quick_folder is None:
            parent = self.debug_directory()
            parent.mkdir(parents=True, exist_ok=True)
            number = 1 + max((int(p.name) for p in parent.iterdir()
                              if p.name.isascii() and p.name.isdigit()), default=0)
            while True:
                folder = parent / str(number)
                try:
                    folder.mkdir()
                except FileExistsError:
                    number += 1
                else:
                    self.quick_folder = folder
                    break
        folder = self.quick_folder
        preview = pixmap(image)
        painter = QPainter(preview)
        try:
            paint_hints(painter, result, pair, True, labels=True, pair_count=count)
            paint_review_marks(painter, result, self.canvas.review_marks, self.canvas.review_layers, self.canvas.missing, self.canvas.expected_patterns)
        finally:
            painter.end()
        with TemporaryDirectory(dir=folder) as temporary:
            board = Path(temporary) / 'board.png'
            annotated = Path(temporary) / 'annotated.png'
            write_image(board, image)
            if not preview.save(str(annotated)):
                raise OSError('注釈画像を保存できませんでした')
            record = Path(temporary) / 'result.json'
            data = result.to_dict() if result is not None else None
            if data and self.settings.debug_mode:
                from .scoring import recognition_settings
                data['app_version'] = __version__
                if self.settings.plan_debug and hasattr(result,'plan_info'):
                    data['lookahead'] = result.plan_info
                if self.settings.speed_details and hasattr(result, 'performance'):
                    data['performance'] = result.performance
                data['recognition_settings'] = recognition_settings(self.settings)
            if data:
                missing = [dict(index=t.index,rect=t.rect,user_missing=True) for t in self.canvas.missing.values()]
                if missing:
                    data['user_missing_tiles'] = missing
                for tile in data['tiles'] + missing:
                    if tile['index'] in self.canvas.expected_patterns:
                        tile['user_expected_pattern'] = self.canvas.expected_patterns[tile['index']]
                    if tile['index'] in self.canvas.review_marks:
                        tile['user_expected'] = self.canvas.review_marks[tile['index']]
                    if tile['index'] in self.canvas.review_layers:
                        tile['user_expected_layer'] = self.canvas.review_layers[tile['index']]
            record.write_text(json.dumps(data,
                                         ensure_ascii=False, indent=2), encoding='utf-8')
            sources = (board, annotated, record)
            heat = getattr(self.last_auto_meter,'map_image',None)
            if (heat is not None and self.settings.debug_mode
                    and heat.shape[:2] == image.shape[:2]):
                heat_file = Path(temporary)/'heatmap.png'
                write_image(heat_file,heat)
                sources += (heat_file,)
            while True:
                n = self.quick_number
                self.quick_number += 1
                targets = [folder / f'{src.stem}{n}{src.suffix}' for src in sources]
                history_target = folder / f'timeline{n}'
                if history_target.exists() or any(path.exists() for path in targets):
                    continue
                published = []
                try:
                    for src, target in zip(sources, targets):
                        src.rename(target)
                        published.append(target)
                except OSError:
                    for path in published:
                        path.unlink()
                    raise
                break
        names = '・'.join(path.name for path in targets)
        self.canvas.clear_review()
        self.status.setText(f'保存しました：{folder}（{names}）')
        if recording:
            if not self.timeline.frames or self.timeline.frames[-1][2] is not image:
                self.timeline.add(image,result,self.settings,'保存時の盤面')
            if not self.timeline.frames:
                self.status.setText('通常の画像とJSONは保存済みです。時系列の画像容量上限を超えました。')
                return
            self.timeline.note('クイックデバッグ',number=n,source=getattr(result,'timeline_id',None))
            job = TimelineJob(history_target,self.timeline.snapshot(self.settings),n)
            job.signals.done.connect(self.timeline_saved)
            job.signals.failed.connect(self.timeline_error)
            self.timeline_busy = True
            self.status.setText(f'{names} を保存しました。時系列{n}を保存中…')
            self.timeline_pool.start(job)

    def closeEvent(self, event):
        self.hud.dismiss()
        self.hud.audio.close()
        self.hud.close()
        self.number_timer.stop()
        self.stall_monitor.events.close()
        self.batch_wake.stop()
        if self.settings.remember_size:
            size = self.normalGeometry().size() if self.isMinimized() else self.size()
            self.settings.last_size = [size.width(), size.height()]
            try:
                self.settings.save(self.config_path)
            except OSError as exc:
                QMessageBox.warning(self, 'ウィンドウサイズの保存に失敗しました', str(exc))
        self.running = False
        self.mini.close()
        self.overlay.close()
        self.cancel_chain()
        self.timer.stop()
        self.early_timer.stop()
        self.early_pool.waitForDone()
        self.follow.stop()
        self.plan_stop.set()
        QApplication.instance().removeEventFilter(self.canvas)
        self.timeline_pool.waitForDone()
        self.plan_pool.waitForDone()
        self.draft_pool.waitForDone()
        self.pool.waitForDone()
        if self.cache.template_watch is not None:
            self.cache.template_watch.close()
        if isinstance(self.provider, PrintWindowCapture):
            self.provider.close()
        super().closeEvent(event)
