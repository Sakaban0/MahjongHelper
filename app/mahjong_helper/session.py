"""Local play records. Counts are observations, never click authorizations."""
from collections import deque
from datetime import datetime
import time


class Session:
    def __init__(self):
        self.pending = deque(maxlen=50)
        self.disappeared = 0
        self.events = deque(maxlen=200)
        self.sent = [0, 0]
        self.failed = self.frames = self.hits = self.predictions = 0
        self.run = self.longest = 0
        self.total_ms = self.seconds = 0.
        self.started = None
        self.slow_until = 0.

    def active(self, active):
        now = time.monotonic()
        if active and self.started is None:
            self.started = now
        if not active and self.started is not None:
            self.seconds += now - self.started
            self.started = None
            self.run = 0

    def submit(self, automatic, faces, board):
        self.pending.append((faces,len(board.tiles)))
        self.sent[int(automatic)] += 1
        self.run = self.run+1 if automatic else 0
        self.longest = max(self.run, self.longest)
        self.record(('オート' if automatic else '数字キー') + ' 送信 ' +
                    ' ・ '.join(f'#{t.index} {t.pattern}' for t in faces))

    def record(self, text):
        self.events.appendleft(datetime.now().strftime('%H:%M:%S')+'  '+text)

    def observe(self, ms, failed, board):
        # Only attribute an exact two-face drop to a single isolated submission.
        if not failed and len(self.pending)==1:
            faces,count = self.pending[0]
            if count == len(board.tiles)+2 and not any(
                    abs(t.rect[0]-f.rect[0]) < .3*f.rect[2] and abs(t.rect[1]-f.rect[1]) < .3*f.rect[3]
                    for f in faces for t in board.tiles):
                self.disappeared += 1
                self.record('両位置から消失（推定）')
        self.pending.clear()
        self.frames += 1
        self.total_ms += ms
        if failed:
            self.failed += 1
            self.run = 0
            self.slow_until = time.monotonic()+2
            self.record('取得失敗判定（両牌が残存）')

    def summary(self):
        elapsed = self.seconds + (time.monotonic()-self.started if self.started is not None else 0)
        manual, auto = self.sent
        return (f'稼働 {int(elapsed)//60}分{int(elapsed)%60}秒　平均認識 {self.total_ms/max(1,self.frames):.1f} ms（{self.frames}回）\n'
                f'数字キー送信 {manual}組　オート送信 {auto}組　最長連続送信 {self.longest}組\n'
                f'消失推定 {self.disappeared}組　両牌残存 {self.failed}組　成否未確定 {manual+auto-self.failed-self.disappeared}組\n'
                f'再認識で次手が一致 {self.hits} / {self.predictions}回')


def batch_interval(settings, queue, slow_until, now, source=None):
    base = settings.batch_pair_interval
    if not settings.adaptive_batch or not queue:
        return base
    if now < slow_until:
        return max(base, .65)
    if source is not queue[0][2] or settings.check_failure or getattr(queue[0][2], 'reserved_move', False):
        return base
    return min(base, max(.12, base*.5))
