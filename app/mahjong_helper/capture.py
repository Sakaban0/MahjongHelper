"""Swappable capture provider: only the selected HWND's client rendering.

Only the target client DC is used for BitBlt. PrintWindow remains the
reference for monitoring and the source of pre-click checks. Neither path
falls back to desktop capture.
"""
import ctypes as C
import time
from collections import Counter
from ctypes import wintypes as W
from dataclasses import dataclass
from typing import Protocol
import os

from threading import Lock
from time import monotonic
import cv2
import numpy as np


@dataclass
class Frame:
    image: np.ndarray
    screen_rect: tuple[int, int, int, int]
    client_size: tuple[int, int]


class CaptureProvider(Protocol):
    def capture(self, hwnd: int, roi: list[float]) -> Frame: ...


if os.name == 'nt':
    user = C.WinDLL('user32', use_last_error=True)
    gdi = C.WinDLL('gdi32', use_last_error=True)
    user.GetDC.argtypes = [W.HWND]
    user.GetDC.restype = W.HDC
    user.ReleaseDC.argtypes = [W.HWND, W.HDC]
    user.GetForegroundWindow.restype = W.HWND
    user.GetClientRect.argtypes = [W.HWND, C.POINTER(W.RECT)]
    user.ClientToScreen.argtypes = [W.HWND, C.POINTER(W.POINT)]
    user.IsIconic.argtypes = [W.HWND]
    user.IsWindow.argtypes = [W.HWND]
    user.IsWindowVisible.argtypes = [W.HWND]
    user.PrintWindow.argtypes = [W.HWND, W.HDC, W.UINT]
    user.GetWindowTextLengthW.argtypes = [W.HWND]
    user.GetWindowTextW.argtypes = [W.HWND, W.LPWSTR, C.c_int]
    user.SetWindowPos.argtypes = [W.HWND, W.HWND, C.c_int, C.c_int, C.c_int, C.c_int, W.UINT]
    user.SetWindowDisplayAffinity.argtypes = [W.HWND, W.DWORD]
    gdi.CreateCompatibleDC.argtypes = [W.HDC]
    gdi.CreateCompatibleDC.restype = W.HDC
    gdi.CreateCompatibleBitmap.argtypes = [W.HDC, C.c_int, C.c_int]
    gdi.CreateCompatibleBitmap.restype = W.HBITMAP
    gdi.SelectObject.argtypes = [W.HDC, W.HGDIOBJ]
    gdi.SelectObject.restype = W.HGDIOBJ
    gdi.DeleteObject.argtypes = [W.HGDIOBJ]
    gdi.DeleteDC.argtypes = [W.HDC]
    gdi.BitBlt.argtypes = [W.HDC,C.c_int,C.c_int,C.c_int,C.c_int,W.HDC,C.c_int,C.c_int,W.DWORD]
    gdi.GdiFlush.argtypes = []
    gdi.PatBlt.argtypes = [W.HDC, C.c_int, C.c_int, C.c_int, C.c_int, W.DWORD]
    gdi.GetDIBits.argtypes = [W.HDC, W.HBITMAP, W.UINT, W.UINT, W.LPVOID, W.LPVOID, W.UINT]


def enable_dpi_awareness():
    if os.name == 'nt':
        # Before QApplication; PER_MONITOR_AWARE_V2, compatible with Qt 6.
        user.SetProcessDpiAwarenessContext(C.c_void_p(-4))


def list_windows():
    if os.name != 'nt':
        return []
    found = []
    callback_type = C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
    def visit(hwnd, _):
        if user.IsWindowVisible(hwnd):
            length = user.GetWindowTextLengthW(hwnd)
            buf = C.create_unicode_buffer(length + 1)
            user.GetWindowTextW(hwnd, buf, length + 1)
            if buf.value:
                found.append((int(hwnd), buf.value))
        return True
    callback = callback_type(visit)
    user.EnumWindows(callback, 0)
    return found


def active(hwnd):
    return os.name == 'nt' and bool(user.IsWindow(hwnd)) and not user.IsIconic(hwnd) and user.GetForegroundWindow() == hwnd


def pressed_pair_numbers():
    if any(user.GetAsyncKeyState(vk) & 0x8000 for vk in (0x10,0x11,0x12,0x5b,0x5c)):
        return set()
    return {digit for digit in range(10) if any(
        user.GetAsyncKeyState(base+digit) & 0x8000 for base in (0x30,0x60))}


def click_pair(hwnd, centers, overlay_hwnd=None):
    # Route client clicks to the game or its rendering child only.
    user.WindowFromPoint.argtypes = [W.POINT]
    user.WindowFromPoint.restype = W.HWND
    user.IsChild.argtypes = [W.HWND, W.HWND]
    user.ScreenToClient.argtypes = [W.HWND, C.POINTER(W.POINT)]
    user.PostMessageW.argtypes = [W.HWND, W.UINT, W.WPARAM, W.LPARAM]
    user.ChildWindowFromPointEx.argtypes = [W.HWND, W.POINT, W.UINT]
    user.ChildWindowFromPointEx.restype = W.HWND
    messages = []
    for x, y in centers:
        point = W.POINT(x, y)
        child = user.WindowFromPoint(point)
        if child == overlay_hwnd and overlay_hwnd:
            child = hwnd
            while child:
                local = W.POINT(x, y)
                if not user.ScreenToClient(child, C.byref(local)):
                    return
                # Skip invisible, disabled and transparent children.
                inner = user.ChildWindowFromPointEx(child, local, 7)
                if not inner or inner == child:
                    break
                child = inner
        if not child or (child != hwnd and not user.IsChild(hwnd, child)):
            return
        if not user.ScreenToClient(child, C.byref(point)):
            return
        messages.append((child, (point.x & 0xffff) | ((point.y & 0xffff) << 16)))
    for child, pos in messages:
        if not active(hwnd):
            return
        for message, keys in ((0x0201,1),(0x0202,0)):
            if not user.PostMessageW(child, message, keys, pos):
                raise RuntimeError('対象ウィンドウにクリックを送れませんでした')
    return True


def client_geometry(hwnd):
    rect, point = W.RECT(), W.POINT(0, 0)
    if not user.GetClientRect(hwnd, C.byref(rect)) or not user.ClientToScreen(hwnd, C.byref(point)):
        raise RuntimeError('対象ウィンドウの座標を取得できません')
    return point.x, point.y, rect.right, rect.bottom


def roi_pixels(width, height, roi):
    x, y, w, h = roi
    left, top = round(x * width), round(y * height)
    right, bottom = round((x+w) * width), round((y+h) * height)
    return left, top, max(1, right-left), max(1, bottom-top)


class BitmapInfoHeader(C.Structure):
    _fields_ = [('size', W.DWORD), ('width', W.LONG), ('height', W.LONG),
                ('planes', W.WORD), ('bits', W.WORD), ('compression', W.DWORD),
                ('image_size', W.DWORD), ('xppm', W.LONG), ('yppm', W.LONG),
                ('used', W.DWORD), ('important', W.DWORD)]


def empty_frame(image):
    if not image.size or image.max() < 5:
        return True
    # Preserve numpy.std's population variance across *all* colour channels.
    deviation = cv2.meanStdDev(image.reshape(-1, 1))[1][0, 0]
    if abs(deviation - 1.) < 1e-8:
        return image.std() < 1
    return deviation < 1


class PrintWindowCapture:
    """One reusable GDI surface shared by the timer and pre-click checks."""
    def __init__(self):
        self._lock = Lock()
        self._key = self._memory = self._bitmap = self._pixels = self._info = None

    def _release(self):
        if self._memory:
            gdi.DeleteDC(self._memory)
        if self._bitmap:
            gdi.DeleteObject(self._bitmap)
        self._key = self._memory = self._bitmap = self._pixels = self._info = None

    def close(self):
        with self._lock:
            self._release()

    def __del__(self):
        if getattr(self, '_memory', None):
            self._release()

    def _prepare(self, hwnd, width, height):
        key = (hwnd, width, height)
        if key == self._key:
            return
        self._release()
        dc = user.GetDC(hwnd)
        if dc:
            try:
                self._memory = gdi.CreateCompatibleDC(dc)
                self._bitmap = gdi.CreateCompatibleBitmap(dc,width,height)
            finally:
                user.ReleaseDC(hwnd, dc)
        if not self._memory or not self._bitmap:
            raise RuntimeError('画像取得用の領域を確保できません')
        self._pixels = np.empty((height,width,4),dtype=np.uint8)
        self._info = BitmapInfoHeader(C.sizeof(BitmapInfoHeader),width,-height,1,32)
        self._key = key

    def capture(self, hwnd, roi):
        if os.name != 'nt':
            raise RuntimeError('ライブ取得はWindows専用です')
        with self._lock:
            try:
                return self._capture(hwnd,roi)
            except Exception:
                self._release()
                raise

    def capture_tile(self, hwnd, roi, rect):
        """Render a fresh client, transferring only the required scanlines."""
        with self._lock:
            try:
                return self._capture(hwnd,roi,rect)
            except Exception:
                self._release()
                raise

    def _capture(self, hwnd, roi, tile=None, *, blit=False):
        if not user.IsWindow(hwnd) or user.IsIconic(hwnd):
            raise RuntimeError('対象が閉じているか最小化されています')
        sx, sy, width, height = client_geometry(hwnd)
        if width < 8 or height < 8 or width * height > 50_000_000:
            raise RuntimeError('取得サイズが範囲外です')
        self._prepare(hwnd,width,height)
        memory, bitmap = self._memory,self._bitmap
        previous = gdi.SelectObject(memory,bitmap)
        if not previous or previous == C.c_void_p(-1).value:
            raise RuntimeError('画像取得用のビットマップを選択できません')
        try:
            # Some renderers report success while painting only part of the frame.
            # Flush BLACKNESS before the renderer uses the DC on another thread.
            if not gdi.PatBlt(memory,0,0,width,height,0x00000042) or not gdi.GdiFlush():
                raise RuntimeError('画像取得用の領域を初期化できません')
            if blit:
                source = user.GetDC(hwnd)
                if not source:
                    raise RuntimeError('対象ウィンドウのDCを取得できません')
                try:
                    if not gdi.BitBlt(memory,0,0,width,height,source,0,0,0x00CC0020):
                        raise RuntimeError('BitBlt転送失敗')
                finally:
                    user.ReleaseDC(hwnd,source)
            elif not user.PrintWindow(hwnd,memory,3):
                raise RuntimeError('PrintWindowに未対応です。スクリーンショットを使用してください')
        finally:
            gdi.SelectObject(memory,previous)
        x,y,w,h = roi_pixels(width,height,roi)
        if tile is not None:
            u,v,tw,th = tile
            if not (0 <= u < u+tw <= w and 0 <= v < v+th <= h and
                    0 <= y+v <= height-th and 0 <= x+u <= width-tw):
                raise RuntimeError('取得する牌が盤面の範囲外です')
            # GDI indexes scans from the bottom even for top-down output.
            start = height-(y+v+th)
            if gdi.GetDIBits(memory,bitmap,start,th,self._pixels.ctypes.data,C.byref(self._info),0) == th:
                patch = cv2.cvtColor(self._pixels[:th,x+u:x+u+tw],cv2.COLOR_BGRA2BGR)
                if not empty_frame(patch):
                    return Frame(patch,(sx+x+u,sy+y+v,tw,th),(width,height))
            # A plain white tile may itself be uniform. Validate the full
            # render without asking the application to draw another frame.
        if gdi.GetDIBits(memory,bitmap,0,height,self._pixels.ctypes.data,C.byref(self._info),0) != height:
            raise RuntimeError('画像の転送に失敗しました')
        # cvtColor allocates an independent contiguous BGR frame, never a view.
        region = self._pixels[y:y+h,x:x+w]
        image = cv2.cvtColor(region,cv2.COLOR_BGRA2BGR) if region.size else region
        if empty_frame(image):
            raise RuntimeError('対象画像が空です。ブラウザの画像取得に未対応の可能性があります')
        if tile is not None:
            return Frame(image[v:v+th,u:u+tw].copy(),(sx+x+u,sy+y+v,tw,th),(width,height))
        return Frame(image,(sx+x,sy+y,image.shape[1],image.shape[0]),(width,height))


class TemporaryMismatch(ValueError):
    def __init__(self,reason,last):
        super().__init__(reason)
        self.last = last


def similarity(before, candidate, after, ignored=()):
    """Compare only pixels stable across two independent reference captures."""
    if any(v.screen_rect != before.screen_rect or v.client_size != before.client_size
           or v.image.shape != before.image.shape for v in (candidate,after)):
        raise ValueError('取得中にウィンドウの位置・サイズが変わりました')
    def close(a,b):
        return cv2.inRange(cv2.absdiff(a.image,b.image),(0,)*3,(8,)*3)
    stable = close(before,after)
    size = stable.size
    if ignored:
        from .core import region_slices
        include = cv2.inRange(stable,0,255)
        for area in region_slices(ignored,*stable.shape[::-1]):
            include[area] = 0
        size = cv2.countNonZero(include)
        stable = cv2.bitwise_and(stable,include)
    n = cv2.countNonZero(stable)
    if not n or n < size*.90:
        raise TemporaryMismatch('画面が変化中です。静止時に再テストしてください',after)
    errors = cv2.subtract(stable,close(after,candidate))
    ratio = 1-cv2.countNonZero(errors)/n
    # A single missing face can occupy less than 1% of the entire board.
    blocks = cv2.resize(errors,(16,12),interpolation=cv2.INTER_AREA)
    return ratio, ratio>=.999 and blocks.max()<=5


class AdaptiveCapture(PrintWindowCapture):
    """BitBlt is limited to monitoring. Input verification always uses PrintWindow."""
    def __init__(self, mode='auto'):
        super().__init__()
        self.stream = None
        self.stream_count = self.delivered = 0
        self.configure(mode)

    def configure(self,mode):
        with self._lock:
            self._end_stream()
            self.stream_block = None
            self.retry_at = self.failures = 0
            self.events = Counter()
            self.ignored = ()
            self.after_click = 0.
            self.mode = mode
            self.target = None
            self.fast = False
            self.used = 0
            self.reason = ''
            self.counts = [0,0,0]

    def _probe(self, hwnd, roi, rounds):
        from time import perf_counter
        timings = [[],[]]
        scores = []
        good = True
        last = None
        for _ in range(rounds):
            frames = []
            for i in (0,1,0):
                start = perf_counter()
                try:
                    frame = self._capture(hwnd,roi,blit=bool(i))
                except (RuntimeError,OSError,cv2.error) as exc:
                    method = 'BitBlt' if i else 'PrintWindow'
                    raise RuntimeError(f'{method}：{exc}') from exc
                timings[i].append((perf_counter()-start)*1000)
                frames.append(frame)
            ratio,ok = similarity(*frames)
            scores.append(ratio)
            good &= ok
            last = frames[-1]
        pw,bb = (float(np.median(t)) for t in timings)
        return last,good,min(scores),pw,bb

    def compare(self,hwnd,roi,rounds=5):
        with self._lock:
            return self._probe(hwnd,roi,rounds)[1:]

    def monitor(self,hwnd,roi):
        with self._lock:
            key = hwnd,client_geometry(hwnd),tuple(roi)
            if self.mode == 'printwindow':
                self.counts[0] += 1
                return self._capture(hwnd,roi)
            if key != self.target:
                self.target = key
                self.used = 0
                self.fast = False
                try:
                    last,ok,ratio,pw,bb = self._probe(hwnd,roi,2)
                    self.fast = ok and (self.mode=='bitblt' or bb<pw)
                    self.reason = '' if self.fast else ('画像不一致' if not ok else '速度差なし')
                    self.counts[0] += 1
                    return last
                except (ValueError,RuntimeError,OSError,cv2.error) as exc:
                    self.reason = str(exc)
                    self.counts[2] += 1
            if self.fast:
                try:
                    self.used += 1
                    if self.used % 12 == 0:
                        last,ok,_,_,_ = self._probe(hwnd,roi,1)
                        if not ok:
                            self.fast = False
                            self.reason = '定期照合で画像不一致'
                            self.counts[2] += 1
                        self.counts[0] += 1
                        return last
                    candidate = self._capture(hwnd,roi,blit=True)
                    gray = cv2.cvtColor(candidate.image,cv2.COLOR_BGR2GRAY)
                    if (cv2.resize(gray,(16,12),interpolation=cv2.INTER_AREA).min() < 2
                            or key[1]!=client_geometry(hwnd)):
                        raise ValueError('黒い領域または位置変更を検出')
                    self.counts[1] += 1
                    return candidate
                except (ValueError,RuntimeError,OSError,cv2.error) as exc:
                    self.fast = False
                    self.reason = str(exc)
                    self.counts[2] += 1
            self.counts[0] += 1
            return self._capture(hwnd,roi)

    def _end_stream(self):
        stream,self.stream = self.stream,None
        if stream is not None:
            try:
                stream.close()
            except Exception:
                self.reason = 'WGC停止時にエラー'
            self.delivered += stream.received

    def stream_stats(self):
        stream = self.stream
        return self.stream_count,self.delivered+(stream.received if stream else 0)

    def suspend(self):
        if not self._lock.acquire(blocking=False):
            return
        try:
            self._end_stream()
        finally:
            self._lock.release()

    def close(self):
        with self._lock:
            self._end_stream()
            self._release()

    def _compare_stream(self,stream,hwnd,roi):
        first = self._capture(hwnd,roi)
        sample = stream.read(self.after_click)
        if sample is None:
            raise RuntimeError(stream.error or '更新を確認できません')
        last = self._capture(hwnd,roi)
        ratio,ok = similarity(first,sample,last,self.ignored)
        if not ok:
            raise TemporaryMismatch(f'画素不一致（一致率 {ratio:.3%}）',last)
        return last,ratio

    def compare_wgc(self,hwnd,roi):
        from .window_stream import WindowStream
        with self._lock:
            stream = WindowStream(hwnd,client_geometry(hwnd),roi)
            try:
                stream.start()
                scores = [self._compare_stream(stream,hwnd,roi)[1] for _ in range(3)]
                return min(scores),stream.received
            finally:
                stream.close()

    def monitor_live(self,hwnd,roi,ignored=()):
        if self.mode == 'printwindow' or not active(hwnd):
            with self._lock:
                self.counts[0] += 1
                return self._capture(hwnd,roi)
        if self.mode == 'bitblt':
            # Honour a requested BitBlt when compatible. Only try WGC if
            # the target has already rejected BitBlt.
            if self.fast or self.target != (hwnd,client_geometry(hwnd),tuple(roi)):
                return self.monitor(hwnd,roi)
        from .window_stream import WindowStream
        with self._lock:
            geometry = client_geometry(hwnd)
            key = hwnd,geometry,tuple(roi)
            if self.stream and self.stream.key != key:
                self._end_stream()
            mask = tuple(map(tuple,ignored))
            if self.ignored != mask or self.stream_block not in (None,key):
                self._end_stream()
                self.stream_block = None
                self.failures = 0
            self.ignored = mask
            retry = self.stream_block == key
            if (not retry or time.monotonic() >= self.retry_at) and active(hwnd):
                try:
                    opening = self.stream is None
                    if opening:
                        if retry:
                            self.events['再接続試行'] += 1
                        self.stream = WindowStream(hwnd,geometry,roi)
                        self.stream.start()
                        self.stream_uses = self.missing = 0
                    if self.stream.error:
                        raise RuntimeError(self.stream.error)
                    if retry or self.stream_uses % 30 == 0:
                        if retry and not opening:
                            self.events['再照合'] += 1
                        last,_ = self._compare_stream(self.stream,hwnd,roi)
                        if retry:
                            self.events['再照合成功' if not opening else '再接続成功'] += 1
                        self.stream_block = None
                        self.failures = self.missing = 0
                        self.stream_uses += 1
                        self.reason = 'BitBlt非対応・WGC使用' if self.mode=='bitblt' else ''
                        self.counts[0] += 1
                        return last
                    self.stream_uses += 1
                    frame = self.stream.read(self.after_click)
                    if frame is not None:
                        self.missing = 0
                        self.stream_count += 1
                        return frame
                    self.events['フレーム待ち'] += 1
                    self.missing += 1
                    if self.missing >= 3:
                        raise RuntimeError('新しいフレームが連続して届きません')
                except TemporaryMismatch as exc:
                    self.failures += 1
                    self.reason = 'WGC：'+str(exc)
                    self.events['画面変化中' if '変化中' in str(exc) else '画素不一致'] += 1
                    self.stream_block = key
                    self.retry_at = time.monotonic()+min(4,.18*2**min(5,self.failures-1))
                    if self.failures >= 3:
                        self._end_stream()
                        self.counts[2] += 1
                    self.counts[0] += 1
                    return exc.last
                except Exception as exc:
                    self.events['停止・'+str(exc)[:64]] += 1
                    self.failures += 1
                    self.retry_at = time.monotonic()+min(30,2**min(5,self.failures))
                    self._end_stream()
                    self.stream_block = key
                    self.counts[2] += 1
                    self.reason = 'WGC：'+str(exc)
            self.counts[0] += 1
            return self._capture(hwnd,roi)

    def hint(self,hwnd,settings,after):
        """Read-only scheduling hint. Cannot validate a click or consume a frame."""
        stream = self.stream
        if (not stream or self.stream_block or stream.key[0]!=hwnd
                or stream.key[2]!=tuple(settings.roi)):
            return None
        try:
            if stream.key[1]!=client_geometry(hwnd):
                return None
        except (OSError,RuntimeError,ValueError):
            return None
        item = stream.peek(max(after,self.after_click))
        if item and time.monotonic()-item[0]<=.05:
            return item[0],item[2].image

    def unchanged_since(self,stamp,previous,hwnd,roi,ignored=()):
        # Suppress a retry only. Never use stream pixels to approve a click.
        stream = self.stream
        if self.stream_block or not stream or stream.key[0]!=hwnd or stream.key[2]!=tuple(roi):
            return False
        item = stream.peek(max(stamp,self.after_click))
        if item is None or item[2].image.shape != previous.shape:
            return False
        if not ignored:
            return cv2.norm(item[2].image,previous,cv2.NORM_INF) == 0
        from .core import region_slices
        diff = cv2.absdiff(item[2].image,previous)
        for area in region_slices(ignored,*previous.shape[:2][::-1]):
            diff[area] = 0
        return not diff.any()
