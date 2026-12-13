"""Visible synthetic Windows test. Does not interact with any real game.

No input injection: click-through is tested by native hit-testing and styles.
"""
import ctypes as C
from ctypes import wintypes as W
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from mahjong_helper.capture import enable_dpi_awareness, PrintWindowCapture, client_geometry, user
enable_dpi_awareness()
from PySide6.QtWidgets import QApplication, QWidget
from PySide6.QtGui import QPainter
from PySide6.QtCore import QTimer
from mahjong_helper.ui import Overlay, pixmap
from mahjong_helper.core import Result, Tile
from tools.make_demo import face


class Target(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('上海ヘルパー 合成画像の動作確認（ゲームではありません）')
        self.resize(500, 350)
        self.move(100, 100)
        self.image = np.full((350, 500, 3), (48, 82, 35), np.uint8)
        self.image[50:130, 50:110] = face('circle')
        self.image[50:130, 250:310] = face('circle')

    def paintEvent(self, event):
        QPainter(self).drawPixmap(self.rect(), pixmap(self.image))


def main():
    app = QApplication([])
    target, overlay = Target(), Overlay()
    capture = PrintWindowCapture()
    report = {}
    state = {}
    target.show()
    target.activateWindow()
    target.raise_()

    def stage1():
        try:
            hwnd = int(target.winId())
            state['before'] = capture.capture(hwnd, [0, 0, 1, 1])
            state['foreground'] = user.GetForegroundWindow()
            a = Tile(1, (50, 50, 60, 80), 'circle', level=0, state='取れる')
            b = Tile(2, (250, 50, 60, 80), 'circle', level=0, state='取れる')
            overlay.result = Result([a, b], [(1, 2)], certified=True)
            overlay.place(state['before'].screen_rect)
            QTimer.singleShot(300, stage2)
        except Exception as exc:
            finish(exc)

    def stage2():
        try:
            hwnd = int(target.winId())
            after = capture.capture(hwnd, [0, 0, 1, 1])
            report['capture_equal_with_overlay'] = bool(np.array_equal(state['before'].image, after.image))
            report['focus_not_stolen'] = user.GetForegroundWindow() == state['foreground']
            get_style = user.GetWindowLongPtrW
            get_style.argtypes = [W.HWND, C.c_int]
            get_style.restype = C.c_ssize_t
            style = get_style(int(overlay.winId()), -20)
            report['transparent_input_style'] = bool(style & 0x20)
            report['no_activate_style'] = bool(style & 0x08000000)
            user.WindowFromPoint.argtypes = [W.POINT]
            user.WindowFromPoint.restype = W.HWND
            x, y, w, h = after.screen_rect
            report['hit_test_reaches_target'] = user.WindowFromPoint(W.POINT(x+80, y+80)) == hwnd
            report['display_affinity_enabled'] = overlay.affinity
            target.move(210, 170)
            QTimer.singleShot(250, stage3)
        except Exception as exc:
            finish(exc)

    def stage3():
        try:
            moved = capture.capture(int(target.winId()), [0, 0, 1, 1])
            overlay.place(moved.screen_rect)
            r = W.RECT()
            user.GetWindowRect.argtypes = [W.HWND, C.POINTER(W.RECT)]
            user.GetWindowRect(int(overlay.winId()), C.byref(r))
            x, y, w, h = moved.screen_rect
            report['move_alignment_physical_pixels'] = (r.left, r.top, r.right-r.left, r.bottom-r.top) == (x, y, w, h)
            target.resize(650, 420)
            QTimer.singleShot(250, stage4)
        except Exception as exc:
            finish(exc)

    def stage4():
        try:
            resized = capture.capture(int(target.winId()), [0, 0, 1, 1])
            overlay.place(resized.screen_rect)
            r = W.RECT()
            user.GetWindowRect(int(overlay.winId()), C.byref(r))
            x, y, w, h = resized.screen_rect
            report['resize_alignment_physical_pixels'] = (r.left, r.top, r.right-r.left, r.bottom-r.top) == (x, y, w, h)
            report['capture_dimensions_match_client'] = resized.image.shape[:2] == (h, w)
            finish()
        except Exception as exc:
            finish(exc)

    def finish(exc=None):
        if exc:
            report['error'] = str(exc)
        directory = Path('test-output')
        directory.mkdir(exist_ok=True)
        (directory/'native-smoke.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2))
        overlay.close()
        target.close()
        app.exit(0 if report and all(v is True for v in report.values()) else 1)

    QTimer.singleShot(400, stage1)
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
