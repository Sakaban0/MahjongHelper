"""Passive diagnostics for the held zero key. No input or focus changes."""
from datetime import datetime
from itertools import combinations
import json
import hashlib
import cv2
from collections import deque
import os
import time
import ctypes as C
from . import capture, projection
from .core import write_image


def timestamp():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')


def destination(hwnd=None):
    if hwnd is None:
        hwnd = capture.user.GetForegroundWindow()
    pid = C.c_ulong()
    if hwnd:
        capture.user.GetWindowThreadProcessId(C.c_void_p(hwnd),C.byref(pid))
    name = ''
    if pid.value:
        kernel = C.WinDLL('kernel32')
        kernel.OpenProcess.restype = C.c_void_p
        handle = kernel.OpenProcess(0x1000,False,pid.value)
        if handle:
            try:
                size = C.c_ulong(1024)
                buf = C.create_unicode_buffer(size.value)
                if kernel.QueryFullProcessImageNameW(C.c_void_p(handle),0,buf,C.byref(size)):
                    name = os.path.basename(buf.value)
            finally:
                kernel.CloseHandle(C.c_void_p(handle))
    return dict(pid=pid.value, executable=name, destination='ヘルパー' if pid.value==os.getpid()
                else '別プロセス' if pid.value else '不明')


def exclusions(board,settings):
    held = {t.index for t in board.tiles if t.visual.get('stock')}
    space = settings.stock_capacity-len(held)
    raw = {frozenset(pair) for pair in getattr(board,'raw_pairs',board.pairs)}
    candidates = {frozenset(pair) for pair in getattr(board,'candidate_pairs',board.pairs)}
    selected = {frozenset(pair) for pair in board.pairs}
    rows = []
    for a,b in combinations(board.tiles,2):
        key = frozenset((a.index,b.index))
        if key in selected:
            continue
        if key not in raw and (not a.pattern or not b.pattern or
                projection.group(board,a)!=projection.group(board,b)):
            continue
        denied = [f'#{t.index} {t.reason}' for t in (a,b) if t.state!='取れる']
        if denied:
            reason = ' / '.join(denied)
        elif key in candidates:
            reason = '候補あり・表示対象外'
        elif getattr(board,'stock_wait',False):
            reason = '保有ペア消去待ち'
        elif settings.stock_regions and space < (1 if key & held else 2):
            reason = '保有の空き不足'
        elif settings.stock_regions and any(not t.pattern for t in board.tiles if t.index in held):
            reason = '保有牌の柄未確定'
        elif key in raw and not key & held and any(k & held and key & k for k in raw):
            reason = '保有ペアと競合'
        else:
            reason = '候補から除外・詳細未確定'
        rows.append(dict(pair=[a.index,b.index],pattern=a.pattern,reason=reason))
    return rows


def reason(w):
    a,b = w.autoplay,w.result
    if w.pending_pair_click:
        return '2枚目の送信待ち'
    if a.halted:
        return '安全停止・0キーを離してください'
    if a.ticket or a.quick_match:
        return '保有移動・消去の確認待ち'
    if w.attempts.pending:
        return '取得結果の確認待ち'
    if w.batch_slots:
        return 'キュー待機・'+(getattr(w,'chain_issue',None) or '次のペアを確認中')
    if not w.validated_frame or b is None:
        return '盤面安定・認識待ち'
    if w.planning_board is b:
        return '先読み計算中'
    if b.pairs:
        return '候補あり・送信条件待ち'
    if a.blocked:
        return '失敗した候補を除外中'
    if getattr(b,'stock_wait',False):
        return '保有ペアの消去待ち'
    if not b.tiles:
        return '検出牌なし'
    if getattr(b,'plan_info',{}).get('timed_out'):
        return '先読み時間切れ'
    if not any(t.state=='取れる' for t in b.tiles):
        return '取得可能な牌なし'
    if not w.settings.auto_stock:
        return 'ペアなし・自動保有OFF'
    if not w.settings.stock_regions:
        return 'ペアなし・保有領域未設定'
    if not (w.settings.suggest_stock and w.settings.lookahead):
        return 'ペアなし・保有提案または先読みOFF'
    if getattr(b,'candidate_pairs',()):
        return '通常候補が残っているため保有移動を保留'
    if not getattr(b,'advice',None):
        return 'ペアなし・保有移動の提案なし'
    moves = len(b.advice.get('move',()))
    held = [t for t in b.tiles if t.visual.get('stock')]
    if any(t.pattern is None for t in held):
        return '保有牌の柄未確定'
    if moves+len(held)>=w.settings.stock_capacity:
        return '保有後の空き不足'
    from .planner import MAX_STOCK_MOVES
    if a.moved > len(held):
        return '保有移動の反映待ち'
    if a.moved+moves > MAX_STOCK_MOVES:
        return '保有移動の連続上限'
    if moves+len(held)==w.settings.stock_capacity-1 and not b.advice.get('recovery'):
        return '残り1枠・回収手順が未確定'
    return 'ペアなし・保有移動の条件未成立'


class ForegroundEvents:
    """Observe foreground transitions on the Qt thread. No window titles."""
    handle = callback = target = None

    def __init__(self):
        self.queue = deque(maxlen=64)

    def close(self):
        if self.handle:
            if not capture.user.UnhookWinEvent(C.c_void_p(self.handle)):
                return
        self.handle = self.callback = self.target = None
        self.queue.clear()

    def watch(self,target):
        if target == self.target or os.name!='nt':
            return
        self.close()
        if not target or self.handle:
            return
        self.target = target
        proc = C.WINFUNCTYPE(None,C.c_void_p,C.c_ulong,C.c_void_p,C.c_long,C.c_long,C.c_ulong,C.c_ulong)
        def changed(hook,event,hwnd,obj,child,tid,ms):
            # Event time is a 32-bit system tick count, including across wraparound.
            delay = (C.windll.kernel32.GetTickCount()-ms) & 0xffffffff
            self.queue.append((time.monotonic()-delay/1000,hwnd or 0))
        self.callback = proc(changed)
        hook = capture.user.SetWinEventHook
        hook.restype = C.c_void_p
        self.handle = hook(3,3,None,self.callback,0,0,0)


class Monitor:
    def __init__(self):
        self.focus = self.lost = self.run = None
        self.action = ''
        self.last_save = -100.
        self.count = 0
        self.recent = deque(maxlen=20)
        self.events = ForegroundEvents()
        self.last_target = None

    def duplicate(self,image,settings,now):
        if not hasattr(image,'shape'):
            return False
        from .core import region_slices
        reduced = cv2.resize(image,(320,192),interpolation=cv2.INTER_AREA)
        for area in region_slices(settings.ignored_regions,320,192):
            reduced[area] = 0
        key = hashlib.blake2s(reduced).digest()
        if any(k==key and now-t<60 for k,t in self.recent):
            return True
        self.recent.append((key,now))
        return False

    def focus_event(self,target,active,now,hwnd=None):
        old = self.focus
        self.focus = target,active
        if not old or old[0]!=target:
            self.lost = None
        elif old[1] and not active:
            self.lost = now
            return dict(event='フォーカス喪失',**destination(hwnd))
        elif active and self.lost is not None:
            elapsed = max(0.,now-self.lost)
            self.lost = None
            return dict(event='フォーカス復帰',elapsed_ms=round(elapsed*1000))

    def due(self,run,now,interval):
        if self.run!=run:
            self.run = run
            self.start = now
            self.saved = self.rechecked = False
        return now-self.start >= max(1.6,interval+.8)

    def poll(self,w):
        now = time.monotonic()
        live = w.running and w.source=='live' and w.hwnd
        debug = w.settings.debug_mode
        if self.last_target!=live:
            self.focus = self.lost = self.run = None
            self.recent.clear()
            self.last_target = live
        if hasattr(w,'debug_directory'):
            self.events.watch(w.hwnd if debug and live else None)
        if not debug and not w.zero_held and self.run is None:
            self.focus = self.lost = None
            return
        active = bool(live and capture.active(w.hwnd))
        if debug and live:
            samples = []
            while self.events.queue:
                stamp,hwnd = self.events.queue.popleft()
                samples.append((stamp,hwnd==w.hwnd,hwnd,'Windows'))
            samples.append((now,active,None,'poll'))
            for stamp,focused,hwnd,source in samples:
                event = self.focus_event(w.hwnd,focused,stamp,hwnd)
                if not event:
                    continue
                event.update(time=timestamp(),source=source,delay_ms=max(0,round((now-stamp)*1000)),
                             last_action=self.action,auto=w.zero_held,
                             wgc=bool(getattr(w.provider,'stream',None)))
                root = w.debug_directory()
                root.mkdir(exist_ok=True,parents=True)
                with (root/'focus.jsonl').open('a',encoding='utf8') as f:
                    print(json.dumps(event,ensure_ascii=False),file=f)
        else:
            self.focus = self.lost = None
        if not active or not w.zero_held or (not getattr(getattr(w,'hud',None),'latched',False) and capture.pressed_pair_numbers()!={0}):
            self.run = None
            if not w.stall_label.isHidden():
                w.stall_label.hide()
            return
        if not self.due((w.hwnd,w.batch_started),now,w.settings.batch_pair_interval):
            if not w.stall_label.isHidden():
                w.stall_label.hide()
            return
        why = reason(w)
        label = 'オート待機　'+why
        if not self.saved and debug and now-self.last_save>=5 and self.count<20 and w.image is not None:
            self.saved = True
            if not self.duplicate(w.image,w.settings,now):
                self.last_save = now
                self.count += 1
                w.save_stall(why,now-self.start,self.action)
        safe = (not w.busy and not w.pending_pair_click and not w.batch_slots
                and not w.attempts.pending and not w.autoplay.ticket and not w.autoplay.quick_match
                and not w.autoplay.halted and not w.autoplay.blocked and w.validated_frame
                and w.result is not None and not w.result.pairs and not w.key_snapshot
                and w.planning_board is not w.result and not w.selecting_region
                and not w.draft_pool.activeThreadCount() and not w.settings.check_failure)
        if safe and not self.rechecked:
            self.rechecked = True
            w.refresh_stalled_board()
        if w.result is not None and not w.result.pairs and w.validated_frame:
            if getattr(self,'detail_board',None) is not w.result:
                self.detail_board = w.result
                rows = exclusions(w.result,w.settings)
                self.detail = rows[0]['reason'] if rows else ''
            if self.detail:
                label += '　'+self.detail
        if self.rechecked:
            label += '　再確認済み' if w.validated_frame and not w.busy else '　再確認中'
        if label!=w.stall_label.text():
            w.stall_label.setText(label)
        if w.stall_label.isHidden():
            w.stall_label.show()


def comparison(before,after):
    from .scoring import match_tiles
    pairs = match_tiles(before['tiles'],after.tiles)
    changes = []
    for old in before['tiles']:
        new = pairs.get(old['index'])
        if new is None:
            continue
        diff = {k:[old.get(k),getattr(new,k)] for k in ('pattern','state','level')
                if old.get(k)!=getattr(new,k)}
        if diff:
            changes.append(dict(before=old['index'],after=new.index,fields=diff))
    matched = {v.index for v in pairs.values()}
    return dict(before_pairs=before['pairs'],changed=changes,
                missing=[t['index'] for t in before['tiles'] if t['index'] not in pairs],
                added=[t.index for t in after.tiles if t.index not in matched])


def save(root,board,annotated,data,extra=None):
    folder = root/'stalls'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    folder.mkdir(parents=True,exist_ok=False)
    write_image(folder/'board.png',board)
    if not annotated.save(str(folder/'annotated.png')):
        raise OSError('注釈画像の保存失敗')
    dump(folder/'result.json',data)
    if extra:
        current,prior,settings,base = extra
        write_image(folder/'observed.png',current)
        if prior:
            pix,record = prior
            write_image(folder/'before.png',pix)
            dump(folder/'before.json',record)
        try:
            from .core import Recognizer
            result = Recognizer(settings,base).analyze(current)
            after = result.to_dict()
            after['exclusions'] = exclusions(result,settings)
            dump(folder/'after.json',after)
            report = dict(source='observed.png',mode='保存画像の独立再認識・操作なし',
                          before_available=bool(prior),after_pairs=result.pairs)
            if prior:
                report.update(comparison(record,result))
                report['identical_pixels'] = (pix.shape==current.shape and
                                              cv2.norm(pix,current,cv2.NORM_INF)==0)
            dump(folder/'comparison.json',report)
        except Exception as exc:
            dump(folder/'comparison.json',dict(error=str(exc)))
            raise
    return folder


def dump(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,
        default=lambda v:v.item() if hasattr(v,'item') else str(v)),encoding='utf8')
