"""Client-only WGC feed. Keep bounded evidence for the most recent frame only."""
from threading import Event
from time import monotonic
import cv2

from .capture import Frame, roi_pixels, empty_frame


class WindowStream:
    def __init__(self, hwnd, geometry, roi):
        self.key = hwnd,geometry,tuple(roi)
        sx,sy,w,h = geometry
        self.crop = roi_pixels(w,h,roi)
        x,y,a,b = self.crop
        self.rect = sx+x,sy+y,a,b
        self.size = w,h
        self.latest = None
        self.event = Event()
        self.error = ''
        self.control = None
        self.closed = False
        self.received = 0
        self.history = ()
        self.consumed = None

    def start(self):
        from windows_capture import WindowsCapture
        cap = WindowsCapture(window_hwnd=self.key[0],cursor_capture=False)

        @cap.event
        def on_frame_arrived(frame,control):
            if not self.closed:
                self.receive(frame)

        @cap.event
        def on_closed():
            self.error = '対象のキャプチャが終了'
            self.event.set()

        self.control = cap.start_free_threaded()
        if not self.event.wait(.75) or self.error:
            raise RuntimeError(self.error or '最初のフレームが届きません')

    def receive(self,frame):
        try:
            if (frame.width,frame.height) != self.size:
                raise ValueError('クライアントと取得画像のサイズが異なります')
            now = monotonic()
            if self.latest and (frame.timespan <= self.latest[1] or now-self.latest[0] < .013):
                return
            x,y,w,h = self.crop
            pixels = frame.frame_buffer[y:y+h,x:x+w]
            if pixels.shape[:2] != (h,w):
                raise ValueError('取得範囲が不正です')
            image = cv2.cvtColor(pixels,cv2.COLOR_BGRA2BGR)
            # Retain raw pixels, never link previous Frame objects into a chain.
            thumb = cv2.resize(image,(96,64))
            change = (cv2.absdiff(thumb,self.history[-1][2]) if self.history else None)
            self.history = self.history[-4:] + ((now,image,thumb,change,frame.timespan),)
            self.latest = now,frame.timespan,Frame(image,self.rect,self.size)
            self.received += 1
        except Exception as exc:
            self.error = str(exc)
        self.event.set()

    def peek(self,after=0.):
        item = self.latest
        if (self.closed or self.error or not item or item[0] <= after
                or monotonic()-item[0] > .075 or item[1] == self.consumed):
            return None
        return item

    def read(self,after=0.):
        item = self.peek(after)
        if item is None:
            return None
        previous = self.consumed
        self.consumed = item[1]
        image = item[2].image
        sample = image[::4,::4]
        if empty_frame(sample) or cv2.resize(sample,(16,12),interpolation=cv2.INTER_AREA).max(axis=2).min()<2:
            raise ValueError('空または一部が黒い画像')
        history = self.history
        # If another callback raced the read, simply omit the shortcut.
        if history and history[-1][4] == item[1]:
            for i in range(len(history)-2,-1,-1):
                stamp,prior,_,_,seq = history[i]
                if stamp <= after or (previous is not None and seq <= previous):
                    break
                if .032 <= item[0]-stamp <= .075:
                    item[2].evidence = (stamp,item[0],prior,tuple(r[3] for r in history[i+1:]))
                    break
        return item[2]

    def close(self):
        self.closed = True
        control,self.control = self.control,None
        if control:
            control.stop()
        self.latest = None
        self.history = ()
