"""Exclusive wall-clock attribution for one held-zero interval."""
from threading import Lock
from time import perf_counter


class AutoMeter:
    # Earlier items win while work overlaps. Idle time follows the GUI's state.
    work = ('クリック送信', '画面取得', '画像認識')
    waits = ('2枚目待ち', '次ペア待ち', '盤面安定待ち', '取得確認待ち', '先読み待ち', 'その他')

    def __init__(self, clock=perf_counter):
        self.clock = clock
        self.lock = Lock()
        self.start = self.last = clock()
        self.totals = dict.fromkeys(self.work+self.waits, 0.)
        self.active = dict.fromkeys(self.work, 0)
        self.counts = dict.fromkeys(self.work, 0)
        self.state = 'その他'
        self.sent = 0
        self.requests = []
        self.by_purpose = {}
        self.saved = {}
        self.retries = {}
        self.second_waits = []
        self.stable_reason = '変化待ち・初回確認'
        self.stable_times = {}
        self.zones = {}
        self.overlap = 0.
        self.draft_setup = 0.
        self.imported = self.import_hits = 0
        self.elapsed = None

    def _advance(self):
        now = self.clock()
        key = next((k for k in self.work if self.active[k]), self.state)
        self.totals[key] += now-self.last
        if self.active['画面取得'] and self.active['画像認識']:
            self.overlap += now-self.last
        if key == '盤面安定待ち':
            label = self.stable_reason
            self.stable_times[label] = self.stable_times.get(label,0.) + now-self.last
        if key == '画面取得':
            self.by_purpose[self.requests[0][1]][0] += now-self.last
        self.last = now

    def stability(self, reason, zones=()):
        with self.lock:
            if self.elapsed is not None:
                return
            self._advance()
            self.stable_reason = reason
            for zone in zones:
                self.zones[zone] = self.zones.get(zone,0)+1

    def wait(self, state):
        with self.lock:
            if self.elapsed is None and state != self.state:
                self._advance()
                self.state = state
                if state != '盤面安定待ち':
                    self.stable_reason = '変化待ち・初回確認'

    def second(self, requested, actual):
        with self.lock:
            if self.elapsed is None:
                self.second_waits.append((requested,actual))

    def imports(self, added=0, used=0):
        with self.lock:
            if self.elapsed is None:
                self.imported += added
                self.import_hits += used

    def retry(self, reason):
        with self.lock:
            if self.elapsed is None:
                self.retries[reason] = self.retries.get(reason,0)+1

    def skip(self, reason):
        with self.lock:
            if self.elapsed is None:
                self.saved[reason] = self.saved.get(reason,0)+1

    def measure(self, name, call, *args, purpose='その他'):
        with self.lock:
            if self.elapsed is None:
                self._advance()
                self.active[name] += 1
                self.counts[name] += 1
                if name == '画面取得':
                    request = (object(),purpose)
                    self.requests.append(request)
                    self.by_purpose.setdefault(purpose,[0.,0])[1] += 1
        try:
            return call(*args)
        finally:
            with self.lock:
                if self.elapsed is None:
                    self._advance()
                    self.active[name] -= 1
                    if name == '画面取得':
                        self.requests.remove(request)

    def finish(self):
        with self.lock:
            if self.elapsed is None:
                self._advance()
                self.elapsed = self.last-self.start

    @property
    def largest(self):
        return max(self.totals, key=self.totals.get)

    def summary(self):
        rate = self.sent/self.elapsed if self.elapsed else 0
        return f'オート {self.elapsed:.2f}秒　送信 {self.sent}組　{rate:.2f}組/秒　最長 {self.largest}'

    def details(self):
        rows = [self.summary(), '']
        for key,seconds in self.totals.items():
            count = f'（{self.counts[key]}回）' if key in self.counts else ''
            share = seconds/self.elapsed if self.elapsed else 0.
            rows.append(f'{key}　{seconds:.3f}秒　{share:.1%}{count}')
        if hasattr(self,'stream_stats'):
            used,received = self.stream_stats
            rows.append(f'WGC　監視に使用 {used}回 ／ 受信 {received}フレーム')
        if hasattr(self,'capture_monitor'):
            (pw,bb,fallback),reason = self.capture_monitor
            rows.append(f'監視結果　PrintWindow {pw}回 ／ WGC停止 {fallback}回')
            if hasattr(self,'stream_stats') and used+pw+bb:
                rows.append(f'WGC稼働率（監視回数基準）　{used/(used+pw+bb):.1%}')
            for name,count in getattr(self,'stream_events',{}).items():
                rows.append(f'WGC　{name}　{count}回')
            if reason:
                rows.append('取得方式の選択理由　'+reason)
        if self.by_purpose:
            rows.extend(['','画面取得の内訳（上記に含む・重複時は先着順）'])
            for label,(secs,n) in sorted(self.by_purpose.items(),key=lambda item:-item[1][0]):
                rows.append(f'{label}　{secs:.3f}秒（{n}回）')
        if self.stable_times:
            rows.extend(['','盤面安定待ちの内訳（直前の観測から次の処理まで）'])
            for label,secs in sorted(self.stable_times.items(),key=lambda item:-item[1]):
                rows.append(f'{label}　{secs:.3f}秒')
        if self.zones:
            rows.append('変化の多い場所（盤面左上基準・上位3区画、重複あり）')
            for (x,y),count in sorted(self.zones.items(),key=lambda item:-item[1])[:3]:
                rows.append(f'横{x*12.5:g}〜{(x+1)*12.5:g}%　縦{y*12.5:g}〜{(y+1)*12.5:g}%　{count}回')
        rows.append(f'画面取得と画像認識の重複時間（参考）　{self.overlap:.3f}秒')
        if self.imported:
            rows.append(f'補完した柄照合の初回利用　{self.import_hits}/{self.imported}件（{self.import_hits/self.imported:.1%}）')
        if self.draft_setup:
            rows.append(f'仮認識の準備（参考・合計に含む）　{self.draft_setup:.3f}秒')
        if self.second_waits:
            delays = [max(0.,actual-target) for target,actual in self.second_waits]
            rows.append(f'2枚目タイマー（{len(delays)}回） 設定計 {sum(x for x,_ in self.second_waits):.3f}秒'
                        f'　遅れ 平均 {1000*sum(delays)/len(delays):.1f}ms／最大 {1000*max(delays):.1f}ms')
        if self.retries:
            rows.append('再確認の原因（待機・再投入の判断回数）')
            rows.extend(f'{key}　{n}回' for key,n in self.retries.items())
        rows.extend(f'{key}　{n}回' for key,n in self.saved.items())
        rows.extend(['', '送信組数は消去成功数とは異なります。',
                     '並行時はクリック送信、画面取得、画像認識の順で時間を集計します。',
                     '盤面安定待ちは画面の変化を確認するまでの待機を含みます。'])
        return '\n'.join(rows)


class StockTiming:
    """Schedule observations only. Never infer a successful match from time."""
    def __init__(self):
        self.delay = .045
        self.reset()

    def reset(self):
        self.next_stock = self.next_retry = 0.
        self.misses = self.retries = 0

    def begin(self, start, learn):
        self.misses = 0
        self.next_stock = start + (self.delay if learn else 0.)

    def miss(self, now, started):
        self.misses += 1
        self.next_stock = min(started+.8, now+min(.060,.012*self.misses))

    def success(self, started, request):
        elapsed = request-started
        if 0 < elapsed < .8:
            self.delay = min(.18,max(.02,.6*self.delay+.4*(elapsed-.015)))
        self.next_stock = 0.

    def defer(self, now, deadline):
        self.retries += 1
        self.next_retry = min(deadline,now+min(.050,.012*self.retries))

    def resumed(self):
        self.retries = 0
        self.next_retry = 0.


class ChainTiming:
    """Predict when to inspect a dependent pair, never whether it is playable."""
    def __init__(self):
        self.last_sent = None
        self.delay = 0.

    def due(self):
        return self.last_sent + self.delay if self.last_sent is not None else 0.

    def confirmed(self, request, retried):
        if self.last_sent is None:
            return
        age = request-self.last_sent
        if 0 < age < .45:
            target = min(.16,max(0.,age-.025)) if retried else max(0.,self.delay-.015)
            self.delay = .45*self.delay+.55*target
