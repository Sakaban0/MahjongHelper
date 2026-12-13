from __future__ import annotations

from dataclasses import dataclass, field, asdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
import json
import math
import time
from itertools import combinations
from collections import OrderedDict
from hashlib import blake2b
import copy

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"画像を読み込めません: {path}")
    return image


def write_image(path, image):
    ok, data = cv2.imencode(Path(path).suffix or '.png', image)
    if not ok:
        raise ValueError('画像の保存に失敗しました')
    data.tofile(str(path))


@dataclass
class Settings:
    tile_width: float = 60
    tile_height: float = 80
    layer_dx: float = -6
    layer_dy: float = -6
    threshold: float = .78
    ambiguity_margin: float = .07
    interval_ms: int = 400
    stable_frames: int = 3
    change_threshold: float = 1.5
    surface_brightness: int = 155
    flat_board: bool = False
    auto_pairs: bool = True
    auto_register: bool = False
    use_bright_face_cue: bool = False
    roi: list = field(default_factory=lambda: [0., 0., 1., 1.])
    window_title: str = ''
    templates: list = field(default_factory=list)

    ignored_regions: list = field(default_factory=list)
    stock_regions: list = field(default_factory=list)
    imported_bundle_entries: list = field(default_factory=list)
    prioritize_stock: bool = True
    prioritize_height: bool = True
    pair_priority: str = 'stock'
    pair_ranks: dict | None = None
    no_pair_text: str = '取れるペアが見つかりません'
    idle_text: str = '待機中'
    recognizing_text: str = '画像認識中'
    found_pairs_text: str = '{件数}件のペアが見つかりました'
    searching_text: str = 'ペアを探しています'
    notice_font_size: int = 18
    no_pair_position: list = field(default_factory=lambda: [.02, .02])
    disjoint_pairs: bool = False
    pair_count: int = 1
    pair_click_interval: float = 0.01
    batch_pair_interval: float = 0.5
    initial_width: int = 1250
    initial_height: int = 900
    show_free_on_main: bool = False
    show_blocked_on_main: bool = False
    grayscale_blocked: bool = False
    auto_pair_trace: bool = False
    target_effect: bool = False
    lookahead: bool = True
    reserve_chain: bool = True
    parallel_chain: bool = True
    endgame: bool = True
    show_chain: bool = False
    preview_steps: int = 2
    animate_chain: bool = True
    lock_method: bool = False
    adaptive_batch: bool = False
    deeper_strategy: bool = False
    auto_stock: bool = False
    auto_recover: bool = False
    sound_enabled: bool = True
    sound_volume: int = 30
    sound_combo: bool = True
    combo_every: int = 5
    pair_tone: str = 'pachi'
    combo_tone: str = 'pachi'
    rising_pitch: bool = True
    sound_pair: bool = True
    sound_auto: bool = True
    sound_failure: bool = True
    dash_speed: int = 45
    chain_opacity: int = 70
    chain_numbers: bool = False
    warn_dead_end: bool = True
    suggest_stock: bool = True
    stock_capacity: int = 4
    plan_debug: bool = True
    search_depth: int = 2
    endgame_tiles: int = 20
    search_ms: int = 10
    mini_window_enabled: bool = False
    speed_main: bool = True
    speed_mini: bool = True
    speed_game: bool = False
    app_theme: str = 'auto'
    hud_enabled: bool = False
    hud_auto: bool = False
    hud_opacity: int = 25
    hud_charts: list = field(default_factory=lambda:['line','radar','wave'])
    hud_sizes: dict = field(default_factory=dict)
    hud_colors: dict = field(default_factory=dict)
    hud_system_cpu: bool = False
    hud_output: str = ""
    hud_designs: dict = field(default_factory=dict)
    hud_theme: str = 'neon'
    hud_positions: dict = field(default_factory=lambda:dict(eta=[.5,.03],heat=[.02,.72],cpu=[.98,.73],spectrum=[.98,.96],history=[.02,.54],suits=[.98,.54],radar=[.98,.03],
                                                           wave=[.02,.18],auto=[.5,.96]))
    hud_position: list = field(default_factory=lambda:[.02,.96])
    speed_details: bool = False
    gap_check: bool = True
    board_history: bool = False
    differential: bool = False
    fast_settle: bool = True
    parallel_masks: bool = True
    early_capture: bool = True
    predict_settle: bool = True
    capture_mode: str = 'auto'
    draft_enabled: bool = True
    draft_throttle: bool = True
    check_failure: bool = False
    exclude_failure: bool = True
    save_failure: bool = False
    collect_cases: bool = False
    collect_success: bool = False
    success_limit_mb: int = 100
    case_limit_mb: int = 200
    tuning_backup: dict = field(default_factory=dict)
    failure_wait: float = .5
    failure_limit: int = 1
    speed_corner: str = '右下'
    speed_font_size: int = 14
    speed_position: list = field(default_factory=list)
    debug_mode: bool = False
    timeline_debug: bool = True
    remember_size: bool = False
    last_size: list = field(default_factory=list)

    @classmethod
    def load(cls, path):
        if not Path(path).exists():
            return cls()
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if isinstance(data.get('hud_charts'),list):
            data['hud_charts'] = ['history' if k=='vu' else k for k in data['hud_charts'] if k!='scatter']
        for field_name in ('hud_positions','hud_designs','hud_colors','hud_sizes'):
            mapping = data.get(field_name)
            if isinstance(mapping,dict) and 'vu' in mapping:
                mapping.setdefault('history',mapping.pop('vu'))
        if isinstance(data.get('hud_positions'),dict):
            data['hud_positions'].pop('scatter',None)
            data['hud_positions'] = {**cls().hud_positions,**data['hud_positions']}
        if 'hud_auto' not in data:
            data['hud_auto'] = data.get('hud_enabled',False)
        obj = cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        obj.validate()
        return obj

    def validate(self):
        if isinstance(self.hud_designs,dict):
            for key,style in self.hud_designs.items():
                if style=='dog':
                    self.hud_designs[key]='cat'
        if type(self.target_effect) is not bool:
            raise ValueError("狙い撃ちの設定が無効です")
        if self.app_theme not in ('auto','dark','white'):
            raise ValueError('アプリの配色が正しくありません')
        if self.capture_mode == 'bitblt':
            self.capture_mode = 'auto'
        if self.capture_mode not in ('auto','printwindow','wgc'):
            raise ValueError('画面取得方式が不正です')
        if not all(type(v) is bool for v in (self.draft_enabled,self.draft_throttle)):
            raise ValueError('仮認識の設定が不正です')
        if type(self.success_limit_mb) is not int or not 1 <= self.success_limit_mb <= 4096:
            raise ValueError('取得成功記録の容量は1〜4096 MBです')
        if type(self.case_limit_mb) is not int or not 1 <= self.case_limit_mb <= 4096:
            raise ValueError('自動収集の容量は1〜4096 MBです')
        if type(self.combo_every) is not int or not 1 <= self.combo_every <= 99:
            raise ValueError('コンボ音の間隔は1〜99組です')
        if any(t not in ('pachi','modern','arcade') for t in (self.pair_tone,self.combo_tone)):
            raise ValueError('効果音の種類が不正です')
        if type(self.sound_volume) is not int or not 0 <= self.sound_volume <= 100:
            raise ValueError('効果音の音量は0〜100です')
        for region in self.ignored_regions + self.stock_regions:
            if len(region) != 4 or not all(math.isfinite(n) for n in region):
                raise ValueError('領域の座標が不正です')
            x,y,w,h = region
            if min(x,y)<0 or min(w,h)<=0 or max(x+w,y+h)>1.00001:
                raise ValueError('領域は盤面画像内で指定してください')
        import re
        if (type(self.hud_system_cpu) is not bool or not isinstance(self.hud_output,str) or self.hud_theme not in ('neon','sunset','jade','ink','tile','mech','retro')
                or not isinstance(self.hud_designs,dict)
                or any(k not in ('line','radar','wave','spectrum','eta','heat','cpu','history','suits','auto') or
                       v not in ('classic','table','pulse','radio','rush','fever','minimal','glass','iso','bold','steam','cute','cat') for k,v in self.hud_designs.items())
                or not isinstance(self.hud_sizes,dict) or not isinstance(self.hud_colors,dict)
                or any(type(v)!=int or not 50<=v<=200 for v in self.hud_sizes.values())
                or any(not isinstance(v,str) or not re.fullmatch('#[0-9a-fA-F]{6}',v) for v in self.hud_colors.values())):
            raise ValueError('HUDのテーマ、サイズまたは色が不正です')
        if (type(self.hud_auto) is not bool or type(self.hud_opacity) is not int
                or not 0<=self.hud_opacity<=100 or not isinstance(self.hud_charts,list)
                or not all(k in ('line','radar','wave','spectrum','eta','heat','cpu','history','suits') for k in self.hud_charts)
                or not isinstance(self.hud_positions,dict)
                or any(not isinstance(self.hud_positions.get(k),list) or len(self.hud_positions[k])!=2
                       or not all(isinstance(v,(int,float)) and 0<=v<=1 for v in self.hud_positions[k])
                       for k in ('spectrum','eta','heat','cpu','history','suits','radar','wave','auto'))):
            raise ValueError('お遊びパネルの設定が不正です')
        if (type(self.hud_enabled) is not bool or not isinstance(self.hud_position,list)
                or len(self.hud_position)!=2 or not all(isinstance(v,(float,int)) and 0<=v<=1
                                                        for v in self.hud_position)):
            raise ValueError('ゲームパネルの設定が不正です')
        if self.speed_position and (len(self.speed_position) != 2 or
                                    not all(0 <= n <= 1 for n in self.speed_position)):
            raise ValueError('認識時間の表示位置が不正です')
        if not 8 <= self.speed_font_size <= 48:
            raise ValueError('認識時間の文字サイズは8〜48です')
        for value, low, high in ((self.preview_steps,1,3), (self.dash_speed,10,150),
                                 (self.chain_opacity,10,100), (self.stock_capacity,1,20),
                                 (self.search_depth,1,8), (self.endgame_tiles,2,40), (self.search_ms,1,100)):
            if type(value) is not int or not low <= value <= high:
                raise ValueError('先読み設定の値が範囲外です')
        if not .1 <= self.failure_wait <= 10 or not 1 <= self.failure_limit <= 10:
            raise ValueError('失敗確認の待機時間または回数が範囲外です')
        if not 0 <= self.batch_pair_interval <= 60:
            raise ValueError('連続取得のペア間隔は0〜60秒です')
        if not 0 <= self.pair_click_interval <= 10:
            raise ValueError('ペアのクリック間隔は0〜10秒です')
        if type(self.pair_count) is not int or not 1 <= self.pair_count <= 99:
            raise ValueError("同時表示するペア数は1〜99組で指定してください")
        if not all(math.isfinite(v) for v in (self.tile_width, self.tile_height, self.layer_dx,
                   self.layer_dy, self.change_threshold, *self.roi)):
            raise ValueError('設定には有限の数値を指定してください')
        if self.tile_width < 8 or self.tile_height < 8:
            raise ValueError('牌の幅・高さは8px以上にしてください')
        if not (0 <= self.threshold <= 1 and 0 <= self.ambiguity_margin <= 1):
            raise ValueError('照合しきい値と候補差は0〜1です')
        if self.interval_ms < 100 or self.stable_frames < 2:
            raise ValueError('確認間隔100ms以上、安定フレーム数2以上が必要です')
        if not 0 <= self.surface_brightness <= 255 or self.change_threshold < 0:
            raise ValueError('表面の明るさは0〜255、変化しきい値は0以上です')
        if len(self.roi) != 4:
            raise ValueError('盤面領域は [左, 上, 幅, 高さ] です')
        x, y, w, h = self.roi
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > 1.00001 or y + h > 1.00001:
            raise ValueError('盤面領域はウィンドウ内の0〜1の比率で指定してください')

    def save(self, path):
        self.validate()
        Path(path).write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding='utf-8')


@dataclass
class Tile:
    index: int
    rect: tuple
    pattern: str | None = None
    confidence: float = 0
    runner_up: float = 0
    board_x: float = 0
    board_y: float = 0
    level: int | None = None
    state: str = '判定不明'
    reason: str = '上下関係未確認'
    above: list = field(default_factory=list)
    access_confirmed: bool = False
    auto_access: str = 'unknown'
    auto_reason: str = ''
    visual: dict = field(default_factory=dict)


@dataclass
class Result:
    tiles: list[Tile]
    pairs: list[tuple[int, int]]
    elapsed_ms: float = 0
    certified: bool = False
    face_size: tuple = ()

    def to_dict(self):
        return asdict(self)


def intersection(a, b):
    x, y, w, h = a
    u, v, s, t = b
    if x+w <= u or u+s <= x or y+h <= v or v+t <= y:
        return 0.
    return max(0., min(x + w, u + s) - max(x, u)) * max(0., min(y + h, v + t) - max(y, v))


def suppress(rects, expected_size=None):
    """Prefer full surfaces, discard nested/near-identical contour candidates."""
    kept = []
    key = (lambda r: abs(r[2]/expected_size[0]-1)+abs(r[3]/expected_size[1]-1)) if expected_size else (lambda r: -r[2]*r[3])
    for rect in sorted(dict.fromkeys(map(tuple,rects)), key=key):
        if all(intersection(rect, r) / min(rect[2] * rect[3], r[2] * r[3]) < .55 for r in kept):
            kept.append(rect)
    return sorted(kept, key=lambda r: (round(r[1] / 4), r[0]))


def _contour_boxes(crop, offset, area, settings):
    contours, _ = cv2.findContours(crop, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE, offset=offset)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if area and not intersection((x,y,w,h), area):
            continue
        ratio = w / h
        expected = settings.tile_width / settings.tile_height
        if not (.48 * settings.tile_width <= w <= 1.6 * settings.tile_width
                and .48 * settings.tile_height <= h <= 1.6 * settings.tile_height):
            continue
        if not .65 * expected <= ratio <= 1.4 * expected:
            continue
        fill = cv2.contourArea(contour) / (w * h)
        if fill >= .72:
            yield x, y, w, h


def _change_regions(delta, dx, dy, depth=0, ox=0, oy=0):
    """Keep distant changes separate. Leave a full contour halo on both sides."""
    x,y,w,h = cv2.boundingRect(delta)
    if not w:
        return []
    region = delta[y:y+h,x:x+w]
    if depth < 3:
        for axis, margin, length in ((0,dx,w),(1,dy,h)):
            if length <= 2*margin:
                continue
            occupied = np.flatnonzero(cv2.reduce(region,axis,cv2.REDUCE_MAX))
            gaps = np.diff(occupied)
            if gaps.size and gaps.max() > 2*margin:
                cut = int(occupied[gaps.argmax()])+1
                parts = ((region[:,:cut],0,0),(region[:,cut:],cut,0)) if axis == 0 else (
                    (region[:cut],0,0),(region[cut:],0,cut))
                return [box for part,u,v in parts for box in
                        _change_regions(part,dx,dy,depth+1,ox+x+u,oy+y+v)]
    return [(ox+x,oy+y,w,h)]


# Only independent OpenCV operations are dispatched. Recognition history,
# contour ordering and all mutable cache updates stay on the caller thread.
def cpu_budget(count):
    # Leave space for the capture and UI threads on smaller CPUs. Mask
    # comparisons are bandwidth bound and do not scale with every SMT thread.
    count = max(1,count or 1)
    return min(8,max(1,count-2)), (1 if count < 6 else 2 if count < 16 else 3)


def available_cpus():
    available = getattr(os,'process_cpu_count',os.cpu_count)() or os.cpu_count() or 1
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        proc = ctypes.c_size_t()
        system = ctypes.c_size_t()
        kernel = ctypes.WinDLL('kernel32')
        if kernel.GetProcessAffinityMask(wintypes.HANDLE(-1),ctypes.byref(proc),ctypes.byref(system)):
            available = min(available,proc.value.bit_count())
    return max(1,available)


_CPU_COUNT = available_cpus()
_CV_LIMIT, _MASK_LIMIT = cpu_budget(_CPU_COUNT)
_mask_workers = ThreadPoolExecutor(max_workers=_MASK_LIMIT, thread_name_prefix="board-mask")


def configure_cpu():
    # OpenCV's thread count is process-wide. Set it only once at startup,
    # before starting any background recognition or capture jobs.
    cv2.setNumThreads(min(_CV_LIMIT,max(1,cv2.getNumThreads())))


def _edge_mask(gray):
    return cv2.morphologyEx(cv2.Canny(gray,60,160),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))


def _mask_changes(mask, old, dx, dy):
    return _change_regions(cv2.absdiff(mask,old),dx,dy)


def surfaces(image, settings, cache=None):
    """Stage 1: bright face segmentation, plus closed edge contours.

    Thickness/partly occluded faces cannot be reliably reconstructed here.
    Partial plausible rectangles remain unknown; no hidden tiles are invented.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    parallel = settings.parallel_masks and gray.size >= 500_000 and _CPU_COUNT > 1
    edge_job = _mask_workers.submit(_edge_mask,gray) if parallel else None
    bright = cv2.inRange(gray, settings.surface_brightness, 255)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    candidates = []
    # A single low threshold joins neighbouring light faces through bevels.
    # Keep additional unclosed high-threshold masks: thin seams must survive.
    masks = [bright]
    masks.extend(cv2.inRange(gray, cutoff, 255) for cutoff in (180, 200, 220, 235)
                 if cutoff > settings.surface_brightness)
    if cv2.countNonZero(cv2.inRange(gray,250,255))/gray.size > .035:
        masks.append(cv2.inRange(gray, 248, 255))
    masks.insert(1,edge_job.result() if edge_job else _edge_mask(gray))
    key = (gray.shape, settings.tile_width, settings.tile_height, settings.surface_brightness, len(masks))
    previous = cache.masks if cache and cache.mask_key == key else []
    updated = []
    dx, dy = math.ceil(1.6*settings.tile_width)+4, math.ceil(1.6*settings.tile_height)+4
    changesets = ([_mask_workers.submit(_mask_changes,mask,old,dx,dy)
                   for mask,(old,_) in zip(masks,previous)] if parallel and previous and _MASK_LIMIT > 1 else None)
    for i, mask in enumerate(masks):
        layer = []
        jobs = [(mask,(0,0),None)]
        if previous:
            old, boxes = previous[i]
            changes = changesets[i].result() if changesets else _mask_changes(mask,old,dx,dy)
            if not changes:
                candidates.extend(boxes)
                updated.append((mask,boxes))
                cache.reused_masks += 1
                continue
            local = []
            for x,y,w,h in changes:
                a,b = max(0,x-dx),max(0,y-dy)
                local.append((mask[b:y+h+dy,a:x+w+dx],(a,b),(x-2,y-2,w+4,h+4)))
            if sum(part.size for part,_,_ in local) < .7*mask.size:
                jobs = local
                layer.extend(r for r in boxes if not any(intersection(r,area) for _,_,area in local))
                cache.reused_masks += 1
                cache.local_regions += len(local)
        for crop,offset,area in jobs:
            layer.extend(_contour_boxes(crop,offset,area,settings))
        if cache:
            layer.sort(key=lambda r: (r[1],r[0]), reverse=True)
            updated.append((mask,layer))
        candidates.extend(layer)
    if cache:
        cache.mask_key, cache.masks = key, updated
    return suppress(candidates, (settings.tile_width, settings.tile_height))


def infer_size(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    masks = [cv2.inRange(gray, cutoff, 255) for cutoff in (160, 180, 200, 220, 235)]
    edges = cv2.Canny(gray, 60, 160)
    masks.append(cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    boxes = []
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            r = cv2.boundingRect(contour)
            if (r[2] >= 15 and r[3] >= 20 and .45 < r[2]/r[3] < 1.1
                    and r[2]*r[3] < image.shape[0]*image.shape[1]*.12
                    and cv2.contourArea(contour)/(r[2]*r[3]) >= .78):
                boxes.append(r)
    if not boxes:
        return None
    # Cluster by relative size, avoiding rounding-bin boundaries. Count distinct
    # locations so repeated thresholds don't outvote many real tile faces.
    # Equal dimensions give identical clusters. Preserve the first seed on ties.
    seeds = dict.fromkeys((r[2],r[3]) for r in boxes)
    clusters = ([r for r in boxes if abs(r[2]/w-1)<.12 and abs(r[3]/h-1)<.12] for w,h in seeds)
    cluster = max(clusters, key=lambda group: len({(round(r[0]/5), round(r[1]/5)) for r in group}))
    return tuple(float(np.median([r[i] for r in cluster])) for i in (2, 3))


def feature(image):
    # Discard border/selection tint. Gradients retain pattern strokes while
    # reducing uniform illumination and face-colour changes.
    h, w = image.shape[:2]
    scale = min(72/w, 96/h)
    resized = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_LINEAR)
    rh, rw = resized.shape[:2]
    padded = np.empty((96, 72, 3), dtype=np.uint8)
    # Skip the median when the retained 12%-88% crop is fully populated.
    if rh < 74 or rw < 56:
        padded[:] = np.median(image.reshape(-1, 3), axis=0)
    padded[(96-rh)//2:(96-rh)//2+rh, (72-rw)//2:(72-rw)//2+rw] = resized
    image = padded
    h, w = image.shape[:2]
    image = image[max(1, int(h * .12)):int(h * .88), max(1, int(w * .12)):int(w * .88)]
    if image.size == 0:
        raise ValueError('見本画像が小さすぎます')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(cv2.GaussianBlur(gray, (5, 5), 1.3), cv2.CV_32F)


def ink_layout(face):
    # Record strong red/green/blue ink by position. Small translations and
    # antialiasing should not change the dominant colour in a large cell.
    hsv = cv2.cvtColor(cv2.resize(face, (60, 72)), cv2.COLOR_BGR2HSV)
    hue, sat, value = cv2.split(hsv[6:-6, 6:-6])
    masks = [(hue < 13) | (hue > 167), (hue >= 34) & (hue <= 90),
             (hue >= 95) & (hue <= 138)]
    return np.stack([(mask & (sat > 75) & (value > 45)).reshape(3,20,3,16).mean(axis=(1,3))
                     for mask in masks])


def compatible_ink(a, b):
    # Veto a substantial coloured mark missing from the corresponding cell.
    return not np.any((np.maximum(a,b) > .16) & (np.minimum(a,b) < .025))


def plain_face(face):
    h, w = face.shape[:2]
    if min(w, h) < 12:
        return False
    # Ignore the bevel only. Even a small printed mark rules out a blank.
    dx, dy = max(1, round(w*.04)), max(1, round(h*.04))
    inside = face[dy:-dy, dx:-dx].astype(np.int16)
    tone = np.median(inside, axis=(0, 1))
    difference = np.abs(inside-tone).max(axis=2)
    return bool(tone.min() >= 165 and np.ptp(tone) <= 32
                and np.percentile(difference, 98) <= 7 and difference.max() <= 20)


def ink_signature(face):
    # Align by printed ink rather than by the (theme-dependent) bevel.
    h,w = face.shape[:2]
    centre = face[round(.10*h):round(.90*h), round(.09*w):round(.91*w)]
    paper = np.percentile(centre, 90, axis=(0,1))
    pigment = np.maximum(0, paper-centre)
    mask = pigment.max(axis=2) > 62
    ys,xs = np.where(mask)
    if len(xs)<30 or np.ptp(xs)<.25*w or np.ptp(ys)<.25*h:
        return None
    pigment[~mask] = 0
    ink = pigment[ys.min():ys.max()+1,xs.min():xs.max()+1].astype(np.float32)
    ih,iw = ink.shape[:2]
    scale = min(34/iw,44/ih)
    ink = cv2.resize(ink,(max(1,round(iw*scale)),max(1,round(ih*scale))),interpolation=cv2.INTER_AREA)
    ih,iw = ink.shape[:2]
    patch = np.zeros((48,38,3),np.float32)
    y,x = (48-ih)//2,(38-iw)//2
    patch[y:y+ih,x:x+iw] = ink
    patch = cv2.GaussianBlur(patch,(3,3),.75)
    return patch / max(1.,np.linalg.norm(patch))


@lru_cache(maxsize=512)
def precise_sample(path, modified, size, reviewed):
    return ink_signature(read_image(path))


def rescue_unknown(image, board, settings, examples):
    """Only name fully accessible, unclassified faces. Never change geometry."""
    held = [t for t in board.tiles if t.visual.get('stock')]
    if not held and len(board.tiles)>15:
        return False
    unknown = [t for t in board.tiles if not t.pattern and t.auto_access=='free'
               and not t.visual.get('stock') and not t.above and not t.visual.get('fragment')]
    if not unknown:
        return False

    def signature(t):
        x,y,w,h = map(round,t.rect)
        if not (0<=x<x+w<=image.shape[1] and 0<=y<y+h<=image.shape[0] and min(w,h)>=20):
            return None
        return ink_signature(image[y:y+h,x:x+w])

    stock = [(t.pattern,signature(t)) for t in held if t.pattern]
    changed = False
    for tile in unknown:
        target = signature(tile)
        if target is None:
            continue
        def rank(samples):
            scores = {}
            for name,sample in samples:
                if sample is not None:
                    scores[name] = max(scores.get(name,0.),float(np.sum(sample*target)))
            return sorted(scores.items(),key=lambda x:-x[1])
        direct = rank(stock)
        margin = max(.055,settings.ambiguity_margin)
        name,score = direct[0] if direct else (None,0.)
        other = direct[1][1] if len(direct)>1 else 0.
        strong = score>=max(.975,settings.threshold) and score-other>=margin
        if not strong and len(board.tiles)>15:
            continue
        refs = rank((pattern,precise_sample(*key)) for pattern,key,_ in examples)
        best,value = refs[0] if refs else (None,0.)
        rival = refs[1][1] if len(refs)>1 else 0.
        if strong:
            if best and best!=name and value>.90:
                continue
            runner = max(other,rival)
            method = '保有牌直接照合'
        elif (value>=max(.977,settings.threshold) and value-rival>=margin
              and (score<.90 or name==best) and not best.startswith('自動-')):
            name,score,runner = best,value,rival
            method = '終盤精密照合'
        else:
            continue
        if score-runner<margin:
            continue
        if name in ('五筒','六筒'):
            from .jade import circle_count
            x,y,w,h = map(round,tile.rect)
            if circle_count(image[y:y+h,x:x+w])!=name:
                continue
        tile.visual['rescue'] = dict(method=method,original_score=tile.confidence,
                                     stock_score=direct[0][1] if direct else None,
                                     template=best,template_score=value)
        tile.pattern,tile.confidence,tile.runner_up = name,min(score,1.),runner
        changed = True
    return changed


def match_stock_faces(image, held, tiles):
    """Record visually verified stock partners when automatic IDs differ."""
    def signature(tile):
        x, y, w, h = tile.rect
        return ink_signature(image[y:y+h, x:x+w])

    samples = [(t, signature(t)) for t in tiles if t.pattern]
    for stock in held:
        if not stock.pattern:
            continue
        sample = signature(stock)
        if sample is None:
            continue
        scores = [(float(np.sum(sample * other)), t) for t, other in samples
                  if other is not None and t is not stock]
        for score, tile in scores:
            if score < .965 or stock.pattern == tile.pattern:
                continue
            if not any(p.startswith('自動-') for p in (tile.pattern, stock.pattern)):
                continue
            rival = max((v for v, t in scores if t.pattern not in
                         (tile.pattern, stock.pattern)), default=0.)
            if score - rival >= .04:
                stock.visual.setdefault('stock_matches', []).append(
                    [tile.index, stock.pattern, tile.pattern])


def atlas_face(face):
    h, w = face.shape[:2]
    scale = min(64/w, 88/h)
    sw, sh = max(1, round(w*scale)), max(1, round(h*scale))
    canvas = np.full((88,64,3), np.median(face.reshape(-1,3), axis=0), np.uint8)
    x, y = (64-sw)//2, (88-sh)//2
    canvas[y:y+sh,x:x+sw] = cv2.resize(face,(sw,sh),interpolation=cv2.INTER_AREA)
    return canvas


@lru_cache(maxsize=1)
def bundled_patterns():
    folder = Path(__file__).resolve().parent / 'visible_refs'
    names = json.loads((folder/'tiles.json').read_text(encoding='utf8'))
    sheet = read_image(folder/'tiles.png')
    entries = []
    for index, name in enumerate(names):
        signature = ink_signature(sheet[88*index:88*(index+1)])
        if signature is not None:
            entries.append((name, signature.ravel()))
    return [name for name, _ in entries], np.stack([v for _, v in entries])


@lru_cache(maxsize=512)
def template_features(path, modified, size, reviewed):
    # File metadata invalidates the entry when a registered sample is replaced.
    sample = read_image(path)
    jade = None
    if reviewed:
        from .jade import glyph
        jade = glyph(sample)
    return feature(sample), ink_layout(sample), plain_face(sample), jade


@lru_cache(maxsize=512)
def scaled_templates(key):
    # feature() always uses the same padded size and crop for sample and target.
    template = template_features(*key)[0]
    variants = []
    for relative in (.88, .94, 1., 1.06, 1.12):
        size = tuple(max(2, round(n * relative)) for n in template.shape[::-1])
        sample = cv2.resize(template, size, interpolation=cv2.INTER_AREA)
        if sample.std() >= .5:
            variants.append(sample)
    return variants


class RecognitionCache:
    def __init__(self):
        self.calibration = None
        self.jade_grid = self.jade_scan = None
        self.grid_matches = 0
        self.grid_reused = False
        self.reused_probes = 0
        self.history = {}
        self.history_key = None
        self.mask_key = None
        self.masks = []
        self.reused_masks = 0
        self.local_regions = self.reused_tiles = 0
        self.local_faces = {}
        self.local_access = {}
        self.layer_snapshot = None
        self.signature = None
        self.template_watch = self.prepared = None
        self.faces = OrderedDict()
        self.inner_faces = OrderedDict()
        self.draft_keys = set()
        self.stock_key = None
        self.held = []


def image_key(image):
    return image.shape, blake2b(image.tobytes(), digest_size=16).digest()


def empty_stock_outline(board, rect):
    # Empty gold frames can produce the same contour as occupied slots.
    # Only discard a rectangle whose interior is uninterrupted green felt.
    x,y,w,h = map(round,rect)
    if min(w,h) < 16 or x < 0 or y < 0 or x+w > board.shape[1] or y+h > board.shape[0]:
        return False
    dx,dy = max(2,w//10),max(2,h//10)
    center = board[y+dy:y+h-dy,x+dx:x+w-dx]
    felt = cv2.inRange(cv2.cvtColor(center,cv2.COLOR_BGR2HSV),(35,90,20),(90,255,145))
    return cv2.countNonZero(felt) >= .99*felt.size


def stock_has_face(board, mask, settings):
    # A thin slot outline alone does not provide a bright patch of tile paper.
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    side = max(3, int(min(settings.tile_width, settings.tile_height) * .12))
    if min(w, h) < 2 * side:
        return True
    region = board[y:y+h, x:x+w]
    bright = cv2.inRange(region, (110, 110, 110), (255, 255, 255))
    bright[~mask[y:y+h, x:x+w]] = 0
    return cv2.boxFilter(bright, -1, (side, side), borderType=cv2.BORDER_CONSTANT).max() >= 100


@lru_cache(maxsize=8)
def _fragment_marks(path, mtime_ns, size):
    mark = cv2.cvtColor(read_image(path),cv2.COLOR_BGR2GRAY)
    return tuple(cv2.resize(mark,None,fx=k,fy=k) for k in (.94,1.,1.04))


class Recognizer:
    def __init__(self, settings, base_dir, cache=None):
        self.cache = cache or RecognitionCache()
        self.cache_hits = self.inner_hits = 0
        self.settings = settings
        registration = (Path(base_dir).absolute() if settings.templates else None,
                        tuple((t['id'],t.get('group'),t['path'],t.get('reviewed_theme'))
                              for t in settings.templates))
        if cache is not None and cache.template_watch is not None:
            if (cache.prepared and cache.prepared[0] == registration
                    and cache.template_watch.unchanged()):
                _,examples,reviewed,blanks,groups,manual = cache.prepared
                self.examples = examples.copy()
                self.jade_samples = reviewed.copy()
                self.blank_ids = blanks.copy()
                self.groups = groups.copy()
                self.has_manual_patterns = manual
                return
            cache.template_watch.close()
            cache.template_watch = cache.prepared = None
        paths = [registration[0] / item['path'] for item in settings.templates]
        if cache is not None and paths:
            # Arm before reading so an edit during preparation will trigger a retry.
            from .template_watch import TemplateWatch
            cache.template_watch = TemplateWatch({path.parent for path in paths})
        signature = []
        self.examples = []
        self.jade_samples = []
        self.blank_ids = set()
        self.groups = {}
        for item,path in zip(settings.templates,paths):
            info = path.stat()
            key = (path.absolute(), info.st_mtime_ns, info.st_size, item.get('reviewed_theme') == 'jade')
            signature.append((item['id'], item.get('group'), key))
            _, layout, blank, jade = template_features(*key)
            if jade is not None:
                self.jade_samples.append((item['id'], jade))
            if blank:
                self.blank_ids.add(item['id'])
            self.examples.append((item['id'], key, layout))
            group = item.get('group') or item['id']
            if item['id'] in self.groups and self.groups[item['id']] != group:
                raise ValueError(f"柄ID {item['id']} のグループ指定が一致していません")
            self.groups[item['id']] = group
        self.has_manual_patterns = any(not key.startswith('自動-') for key in self.groups)

        if self.cache.signature != signature:
            self.cache.signature = signature
            self.cache.draft_keys.clear()
            self.cache.faces.clear()
            self.cache.inner_faces.clear()
            self.cache.local_faces.clear()
            self.cache.stock_key = None
        if cache is not None and cache.template_watch is not None:
            cache.prepared = (registration,self.examples.copy(),self.jade_samples.copy(),
                              self.blank_ids.copy(),self.groups.copy(),self.has_manual_patterns)

    def named_pattern(self, crop):
        signature = ink_signature(atlas_face(crop))
        if signature is None:
            return None
        names, matrix = bundled_patterns()
        similarities = np.einsum('ij,j->i', matrix, signature.ravel())
        best = int(similarities.argmax())
        name, value = names[best], float(similarities[best])
        rival = max(float(v) for n, v in zip(names, similarities) if n != name)
        if value >= max(.948, self.settings.threshold) and value-rival >= max(.023, self.settings.ambiguity_margin*.4):
            return name, min(value, 1.), rival
        return None

    def draft_hit(self, kind, key):
        imported = self.cache.draft_keys
        if imported and (kind,key) in imported:
            imported.remove((kind,key))
            self.import_hits = getattr(self,'import_hits',0)+1

    def classify(self, crop):
        key = (self.settings.threshold, self.settings.ambiguity_margin,
               self.settings.auto_register, image_key(crop))
        faces = self.cache.faces
        if key in faces:
            self.cache_hits += 1
            self.draft_hit("faces",key)
            faces.move_to_end(key)
            return faces[key]
        value = self._classify(crop)
        faces[key] = value
        if len(faces) > 512:
            self.cache.draft_keys.discard(("faces",faces.popitem(last=False)[0]))
        return value

    def _classify(self, crop):
        named_match = self.named_pattern(crop) if self.settings.auto_register else None
        if named_match and not self.has_manual_patterns:
            return named_match
        target = feature(crop)
        layout = ink_layout(crop)
        # Cache only when every input to template matching is identical.
        key = (self.settings.threshold, self.settings.ambiguity_margin,
               self.settings.auto_register, named_match, image_key(target), layout.tobytes())
        inner = self.cache.inner_faces
        if key in inner:
            self.draft_hit("inner_faces",key)
            inner.move_to_end(key)
            self.inner_hits += 1
            self.cache_hits += 1
            return inner[key]
        value = self._match_features(target, layout, named_match)
        inner[key] = value
        if len(inner) > 512:
            self.cache.draft_keys.discard(("inner_faces",inner.popitem(last=False)[0]))
        return value

    def _match_features(self, target, layout, named_match):
        if not self.examples:
            return named_match or (None, 0., 0.)
        target_std = target.std()
        # Face bounds vary by a few pixels with bevels/highlights. Search small
        # translations instead of requiring the glyph to land on identical pixels.
        search = cv2.copyMakeBorder(target, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=0)
        scores = {}
        if not hasattr(self, '_layouts'):
            self._layouts = np.stack([item[2] for item in self.examples])
        conflicts = ((layout > .16) & (self._layouts < .025)) | ((layout < .025) & (self._layouts > .16))
        for index in np.flatnonzero(~conflicts.any(axis=(1, 2, 3))):
            pattern, key, _ = self.examples[index]
            best = -1.
            for sample in scaled_templates(key) if target_std >= .5 else ():
                score = float(cv2.minMaxLoc(cv2.matchTemplate(search, sample, cv2.TM_CCOEFF_NORMED))[1])
                if np.isfinite(score):
                    best = max(best, score)
            scores[pattern] = max(scores.get(pattern, -1), best)
        ranked = sorted(scores.items(), key=lambda p: (-p[1], p[0]))
        if not ranked:
            return named_match or (None, 0., 0.)
        pattern, score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.
        if score < self.settings.threshold or score - second < self.settings.ambiguity_margin:
            pattern = None
        if named_match and (pattern is None or pattern.startswith('自動-')):
            return named_match
        return pattern, max(0., score), max(0., second)

    def analyze(self, image, on_pair_search=None):
        self.method_reused = False
        self.cache_hits = self.inner_hits = 0
        self.timings = {}
        self.stock_mode = '未設定'
        self.cache.reused_masks = 0
        self.cache.local_regions = self.cache.reused_tiles = 0
        self.cache.grid_reused = False
        self.cache.grid_matches = 0
        self.cache.reused_probes = 0
        start = time.perf_counter()
        result = self._run(image, on_pair_search)
        if (not getattr(self,'draft_board_only',False) and self.settings.auto_pairs
                and rescue_unknown(image,result,self.settings,self.examples)):
            evaluate(result,self.settings,self.groups,certified=result.certified)
        result.elapsed_ms = (time.perf_counter()-start)*1000
        self.timings['other_ms'] = max(0, result.elapsed_ms - sum(self.timings.values()))
        if self.settings.speed_details:
            result.performance = {k: round(v, 2) for k, v in self.timings.items()}
            result.performance.update(cpu_count=_CPU_COUNT, cv_threads=cv2.getNumThreads(),
                                      mask_workers=_MASK_LIMIT if self.settings.parallel_masks and _CPU_COUNT>1 else 0,
                                      reused_tiles=self.cache.reused_tiles, local_regions=self.cache.local_regions,
                                      grid_reused=self.cache.grid_reused, grid_matches=self.cache.grid_matches, reused_probes=self.cache.reused_probes,
                                      method_reused=getattr(self,'method_reused',False),reused_masks=self.cache.reused_masks, stock_mode=self.stock_mode, cache_hits=self.cache_hits, inner_hits=self.inner_hits,
                                      analysis_ms=round(result.elapsed_ms, 2))
        return result

    def _run(self, image, on_pair_search=None):
        settings = self.settings
        if not (settings.ignored_regions or settings.stock_regions):
            return self._analyze(image, on_pair_search) if on_pair_search else self._analyze(image)
        height, width = image.shape[:2]

        def region_mask(regions):
            mask = np.zeros((height, width), dtype=bool)
            for area in region_slices(regions, width, height):
                mask[area] = True
            return mask

        ignored = region_mask(settings.ignored_regions)
        stock = region_mask(settings.stock_regions) & ~ignored
        board = image.copy()
        for area in region_slices(settings.ignored_regions,width,height):
            board[area] = 0

        def inside(tile, mask):
            x,y,w,h = tile.rect
            return mask[min(height-1,int(y+h/2)),min(width-1,int(x+w/2))]

        held = []
        stock_start = time.perf_counter()
        light = getattr(self,'draft_board_only',False)
        if stock.any():
            if not light:
                held = self._stock_tiles(board, stock, inside)
            for area in region_slices(settings.stock_regions,width,height):
                board[area] = 0
        self.timings['stock_ms'] = (time.perf_counter()-stock_start)*1000
        if light:
            # The speculative board excludes the entire tray, including animations.
            return self._analyze(board)
        result = getattr(self,'reuse_board',None)
        if result is None:
            result = self._analyze(board)
        excluded = ignored | stock
        result.tiles = [t for t in result.tiles if not inside(t, excluded)]
        for tile in held:
            tile.visual['stock'] = True
        result.tiles.extend(held)
        for index, tile in enumerate(result.tiles, 1):
            tile.index = index
        final_start = time.perf_counter()
        if on_pair_search:
            on_pair_search()
        if held:
            match_stock_faces(image, held, result.tiles)
        evaluate(result, settings, self.groups, certified=result.certified)
        self.timings["pairs_and_layers_ms"] = self.timings.get("pairs_and_layers_ms", 0) + (time.perf_counter()-final_start)*1000
        return result

    def _stock_tiles(self, board, stock, inside):
        settings = self.settings
        if not stock_has_face(board, stock, settings):
            self.stock_mode = '空'
            self.cache.stock_key = None
            return []
        x, y, w, h = cv2.boundingRect(stock.view(np.uint8))
        px, py = int(settings.tile_width), int(settings.tile_height)
        context = board[max(0,y-py):y+h+py, max(0,x-px):x+w+px]
        key = (board.shape, x, y, image_key(stock[y:y+h, x:x+w]), image_key(context),
               settings.tile_width, settings.tile_height, settings.surface_brightness,
               settings.auto_pairs, settings.auto_register, settings.flat_board,
               settings.threshold, settings.ambiguity_margin, settings.layer_dx, settings.layer_dy,
               settings.use_bright_face_cue)
        if self.cache.stock_key == key:
            self.stock_mode = '再利用'
            return copy.deepcopy(self.cache.held)
        # Isolated trays contain flat, fully exposed faces. Keep the full-board
        # fallback when there are unexplained bright areas or uncertain labels.
        origin_x, origin_y = max(0, x-px), max(0, y-py)
        remaining = stock[y:y+h, x:x+w].copy()
        held = []
        for u, v, tw, th in surfaces(context, settings):
            a, b = origin_x+u, origin_y+v
            if not stock[b+th//2, a+tw//2]:
                continue
            if not (.85*px <= tw <= 1.15*px and .85*py <= th <= 1.15*py):
                break
            pattern, score, rival = self.classify(board[b:b+th, a:a+tw])
            if not pattern or score < .94 or pattern.startswith('自動-'):
                break
            held.append(Tile(len(held)+1, (a, b, tw, th), pattern, score, rival,
                             a/settings.tile_width, b/settings.tile_height))
            remaining[max(0,b-y):b-y+th, max(0,a-x):a-x+tw] = False
        else:
            if held and (not remaining.any() or not stock_has_face(board[y:y+h, x:x+w], remaining, settings)):
                self.stock_mode = '領域のみ'
        if self.stock_mode != '領域のみ':
            self.stock_mode = '全体確認'
            held = [t for t in self._analyze(board, stock_pass=True).tiles if inside(t, stock)]
        held = [tile for tile in held if not empty_stock_outline(board, tile.rect)]
        # Stock slots need not share the board grid. Resolve anonymous
        # labels from the face itself before comparing them to board tiles.
        from .alternate import identify, match, set_group
        theme = identify(board)
        for tile in held:
            if theme == 'jade':
                from .jade import expand_stock_face
                expand_stock_face(board, tile, stock)
            if tile.pattern and not tile.pattern.startswith('自動-'):
                continue
            matched = None
            if theme == 'jade':
                from .jade import classify
                x, y, w, h = tile.rect
                matched, _ = classify(board[y:y+h, x:x+w])
            elif theme in ('green', 'blue', 'teal'):
                matched = match(board, tile.rect, theme)
            if matched:
                tile.pattern, tile.confidence, tile.runner_up = matched
                set_group(tile)
        if theme == 'jade':
            from .jade import verify_faces
            verify_faces(board, held)
        self.cache.held = copy.deepcopy(held)
        self.cache.stock_key = key if held else None
        return held

    def _analyze(self, image, on_pair_search=None, stock_pass=False):
        start = phase = time.perf_counter()
        tiles = []
        settings = self.settings
        # Scoped to this exact board (stock and main passes use different pixels).
        @lru_cache(maxsize=1)
        def measured_size():
            return infer_size(image)

        reuse = False
        lock = settings.lock_method and settings.auto_pairs and not settings.flat_board and not stock_pass
        if lock:
            from dataclasses import replace
            key = (image.shape, settings.tile_width, settings.tile_height, settings.auto_register,
                   settings.layer_dx, settings.layer_dy, settings.threshold)
            sample = cv2.resize(image, (64,48), interpolation=cv2.INTER_AREA)
            prior = self.cache.calibration
            if prior and prior[0] == key and np.mean(cv2.absdiff(sample,prior[1])) < 9:
                settings = replace(settings, tile_width=prior[2],tile_height=prior[3])
                theme = prior[4]
                reuse = True
        if settings.differential and not stock_pass:
            rects = surfaces(image, settings, self.cache)
        else:
            rects = surfaces(image, settings)
        if reuse:
            w,h = settings.tile_width,settings.tile_height
            votes = sum(.9*w <= a <= 1.1*w and .9*h <= b <= 1.1*h for _,_,a,b in rects)
            if votes < max(4,len(rects)*.55) or abs(len(rects)-prior[5]) > max(6,prior[5]*.3):
                reuse = False
                settings = self.settings
                rects = surfaces(image, settings)
        if not reuse and settings.auto_pairs and not settings.flat_board:
            def full_faces(rectangles, width, height):
                return sum(.91*width < w < 1.09*width and .91*height < h < 1.09*height
                           for _, _, w, h in rectangles)

            support = full_faces(rects, settings.tile_width, settings.tile_height)
            if support < max(4, len(rects)*.2):
                estimate = measured_size()
                if estimate:
                    from dataclasses import replace
                    candidate = replace(settings, tile_width=estimate[0], tile_height=estimate[1])
                    alternatives = surfaces(image, candidate)
                    if full_faces(alternatives, *estimate) >= max(10, 3*support, len(alternatives)*.65):
                        settings, rects = candidate, alternatives
        # A browser zoom change scales both axes together. Require several
        # independently detected faces before overriding the saved calibration.
        if not reuse and settings.auto_pairs and not settings.flat_board and len(rects) >= 5:
            widths, heights = zip(*[(w, h) for _, _, w, h in rects])
            w, h = float(np.median(widths)), float(np.median(heights))
            sx, sy = w/settings.tile_width, h/settings.tile_height
            agreement = sum(abs(a/w-1)<.1 and abs(b/h-1)<.1 for a,b in zip(widths, heights))
            # New artwork can change the aspect ratio as well as the scale.
            # Require independent contour agreement for a change of proportions.
            changed_shape = False
            if max(abs(sx-1),abs(sy-1)) > .10:
                estimate = measured_size()
                changed_shape = estimate is not None and abs(estimate[0]/w-1)<.06 and abs(estimate[1]/h-1)<.06
                if estimate and len(rects)>=25:
                    def supporting(size):
                        return sum(abs(a/size[0]-1)<.10 and abs(b/size[1]-1)<.10 for a,b in zip(widths,heights))
                    votes = supporting(estimate)
                    if votes >= max(10, 2*supporting((settings.tile_width,settings.tile_height))):
                        w,h = estimate
                        changed_shape = True
                        agreement = len(rects)
            if (changed_shape or (abs(sx/sy-1)<.12 and abs(sx-1)>.15)) and agreement >= max(5, len(rects)*.65):
                from dataclasses import replace
                settings = replace(settings, tile_width=w, tile_height=h)
                rects = surfaces(image, settings)
        from .alternate import identify, blue_size, read_board
        if not reuse:
            theme = identify(image) if settings.auto_pairs and settings.auto_register and not settings.flat_board else None
        if theme and not reuse:
            size = blue_size(image) if theme == 'blue' else measured_size()
            if size and theme in ('green', 'teal') and not .69 < size[0]/size[1] < .89:
                size = None
            if size and max(abs(size[0]/settings.tile_width-1), abs(size[1]/settings.tile_height-1))>.08:
                from dataclasses import replace
                settings = replace(settings, tile_width=size[0], tile_height=size[1])
                rects = surfaces(image, settings)
        if lock:
            if not reuse:
                self.cache.calibration = (key,sample,settings.tile_width,settings.tile_height,theme,len(rects))
            self.method_reused = reuse
        if theme == 'jade':
            # Require several full faces before using their scale to reject slivers.
            tw, th = settings.tile_width, settings.tile_height
            if sum(.87*tw <= w <= 1.15*tw and .87*th <= h <= 1.15*th for _,_,w,h in rects) >= 5:
                rects = [r for r in rects if r[2] >= .65*tw or r[3] >= .65*th]
        if not stock_pass:
            self.timings['detection_ms'] = (time.perf_counter()-phase)*1000
            phase = time.perf_counter()
        local = settings.differential and not stock_pass
        faces = {}
        for index, rect in enumerate(rects, 1):
            x, y, w, h = rect
            crop = image[y:y+h, x:x+w]
            if local:
                key = (tuple(rect),settings.threshold,settings.ambiguity_margin,settings.auto_register)
                prior = self.cache.local_faces.get(key)
                if prior and cv2.norm(crop,prior[0],cv2.NORM_INF) == 0:
                    faces[key] = prior
                    self.cache_hits += 1
                else:
                    faces[key] = (crop.copy(),self.classify(crop),plain_face(crop))
                pattern,score,second = faces[key][1]
            else:
                pattern,score,second = self.classify(crop)
            tile = Tile(index, rect, pattern, score, second,
                        x / settings.tile_width, y / settings.tile_height)
            # Local surface/side evidence does not determine an absolute level.
            tile.level = 0 if self.settings.flat_board else None
            tiles.append(tile)
        if local:
            self.cache.local_faces = faces
        if not stock_pass:
            self.timings['classification_ms'] = (time.perf_counter()-phase)*1000
            phase = time.perf_counter()
        for tile in tiles:
            w, h = tile.rect[2:]
            if not (.85 <= w/self.settings.tile_width <= 1.15 and .85 <= h/self.settings.tile_height <= 1.15):
                tile.level = None  # merged/partial faces need manual separation
        result = Result(tiles, [], face_size=(settings.tile_width, settings.tile_height))
        if self.settings.auto_pairs and not self.settings.flat_board:
            from .visual_access import infer_accessibility
            infer_accessibility(image, tiles, settings, self.cache if local else None)
        for tile in tiles:
            x, y, w, h = tile.rect
            if not (.94 <= w/settings.tile_width <= 1.07 and .94 <= h/settings.tile_height <= 1.07):
                continue
            if local:
                if not faces[(tuple(tile.rect),settings.threshold,settings.ambiguity_margin,settings.auto_register)][2]:
                    continue
            elif not plain_face(image[y:y+h, x:x+w]):
                continue
            if any(intersection(tile.rect, other.rect) > .025*w*h for other in tiles if other is not tile):
                continue
            # Uniform pixels alone are not a tile. Require contrast against the
            # immediate exterior on at least three sides of this detected face.
            if x < 2 or y < 2 or x+w+2 > image.shape[1] or y+h+2 > image.shape[0]:
                continue
            tone = np.median(image[y+2:y+h-2,x+2:x+w-2], axis=(0,1))
            borders = (image[y-2,x+2:x+w-2], image[y+h+1,x+2:x+w-2],
                       image[y+2:y+h-2,x-2], image[y+2:y+h-2,x+w+1])
            if sum(np.median(np.abs(edge-tone).max(axis=1)) > 10 for edge in borders) >= 3:
                if len(self.blank_ids) <= 1:
                    tile.pattern = next(iter(self.blank_ids), '白')
                    tile.confidence = float(np.mean(np.abs(image[y+2:y+h-2,x+2:x+w-2]-tone).max(axis=2)<=7))
                    tile.visual['blank_face'] = True
        if not stock_pass:
            self.timings['access_ms'] = (time.perf_counter()-phase)*1000
            phase = time.perf_counter()
        if settings.auto_register:
            self.discover_patterns(image, tiles, settings)
        ivory = False
        if settings.auto_pairs and not settings.flat_board:
            from .ivory import apply_board
            cache = None if stock_pass else self.cache
            if cache is not None:
                # A large removal can invalidate the detector's size lock.
                # Preserve the geometry only for a fresh same-theme anchor check.
                if theme != 'jade' or not lock or (not reuse and not settings.board_history):
                    cache.jade_grid = None
                if theme != 'jade' or not settings.differential:
                    cache.jade_scan = None
            ivory = read_board(image, result, settings, theme, cache) if theme else apply_board(image, result, settings)
        if theme == 'jade':
            from .jade import recover_shaded_faces, verify_faces
            if self.jade_samples:
                from .jade import identify_reviewed_faces
                identify_reviewed_faces(image, result.tiles, self.jade_samples)
            recover_shaded_faces(image, result)
            verify_faces(image, result.tiles)
            if settings.gap_check and not stock_pass:
                from .memory import bridge_gaps
                bridge_gaps(image, result.tiles)
        if not stock_pass and settings.board_history:
            from .memory import remember
            key = (image.shape, theme, settings.tile_width, settings.tile_height)
            if self.cache.history_key != key:
                self.cache.history.clear()
            self.cache.history_key = key
            remember(self.cache, image, result.tiles)
        if not stock_pass:
            self.timings['theme_ms'] = (time.perf_counter()-phase)*1000
            phase = time.perf_counter()
        if on_pair_search:
            on_pair_search()
        evaluate(result, self.settings, self.groups, certified=self.settings.flat_board)
        if not settings.flat_board:
            self.find_visible_fragments(image, result, settings)
        if not settings.flat_board and not ivory:
            from .layers import estimate_layers
            geometry = (settings.tile_width, settings.tile_height, settings.layer_dx, settings.layer_dy,
                        tuple(tuple(t.rect) for t in result.tiles))
            saved = self.cache.layer_snapshot if local else None
            if saved and saved[0] == geometry:
                for tile,level in zip(result.tiles,saved[1]):
                    tile.visual['estimated_layer'] = level
            else:
                estimate_layers(result.tiles, settings)
                if local:
                    self.cache.layer_snapshot = geometry,tuple(t.visual.get('estimated_layer') for t in result.tiles)
            prioritize_pairs(result, settings)
        if not stock_pass:
            self.timings['pairs_and_layers_ms'] = (time.perf_counter()-phase)*1000
        result.elapsed_ms = (time.perf_counter() - start) * 1000
        return result

    def find_visible_fragments(self, image, result, settings):
        # A clipped corner can drop contour fill below the full-face threshold.
        # Recover only near-full-size contours with a distinctive visible mark.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        contours, _ = cv2.findContours(cv2.inRange(gray, 220, 255), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        marks = None
        for contour in contours:
            rect = cv2.boundingRect(contour)
            x,y,w,h = rect
            if not (.85 < w/settings.tile_width < 1.2 and .85 < h/settings.tile_height < 1.2):
                continue
            if cv2.contourArea(contour)/(w*h) < .48:
                continue
            if any(intersection(rect,t.rect) > .65*min(w*h,t.rect[2]*t.rect[3]) for t in result.tiles):
                continue
            crop = cv2.resize(gray[y:y+h,x:x+w], (69,101))
            scores = []
            if marks is None:
                marks = []
                refs = Path(__file__).resolve().parent/'visible_refs'
                for name,file in [('北','north.png'),('梅','plum.png')]:
                    path = refs/file
                    if path.is_file():
                        info = path.stat()
                        marks.append((name,_fragment_marks(path,info.st_mtime_ns,info.st_size)))
            search = cv2.copyMakeBorder(crop,3,3,3,3,cv2.BORDER_REPLICATE)
            for name, variants in marks:
                score = max(float(cv2.matchTemplate(search[:, :68], variant,
                            cv2.TM_CCOEFF_NORMED).max()) for variant in variants)
                scores.append((score,name))
            scores.sort(reverse=True)
            if not scores or scores[0][0]<.86 or (len(scores)>1 and scores[0][0]-scores[1][0]<.10):
                continue
            score,name = scores[0]
            result.tiles.append(Tile(len(result.tiles)+1,rect,name,score,
                board_x=x/settings.tile_width,board_y=y/settings.tile_height,
                reason='見えている柄の部分照合。側面・重なりは未確認',
                auto_reason='部分照合のため空き判定を保留'))

    def discover_patterns(self, image, tiles, settings):
        import hashlib
        samples = []
        for tile in tiles:
            x, y, w, h = tile.rect
            if tile.pattern or tile.confidence >= settings.threshold-settings.ambiguity_margin:
                continue
            if not (.80 <= w/settings.tile_width <= 1.15 and .80 <= h/settings.tile_height <= 1.15):
                continue
            crop = image[y:y+h, x:x+w]
            feature_map = feature(crop)
            if feature_map.std() < 2:
                continue
            samples.append((tile, feature_map, crop, ink_signature(crop)))
        variants = {}
        for i, (tile, target, crop, ink) in enumerate(samples):
            search = None
            for j in range(i):
                other, template, other_crop, other_ink = samples[j]
                if intersection(tile.rect, other.rect):
                    continue
                if search is None:
                    search = cv2.copyMakeBorder(target,8,8,8,8,cv2.BORDER_CONSTANT)
                if j not in variants:
                    variants[j] = tuple(cv2.resize(template,
                        (round(template.shape[1]*k),round(template.shape[0]*k)),
                        interpolation=cv2.INTER_AREA) for k in (.88,.94,1.,1.06,1.12))
                score = max(float(cv2.matchTemplate(search,v,cv2.TM_CCOEFF_NORMED).max())
                            for v in variants[j])
                score = max(score, float(cv2.matchTemplate(target, template[3:-3,3:-3], cv2.TM_CCOEFF_NORMED).max()))
                if ink is not None and other_ink is not None:
                    similarity = float(np.sum(ink*other_ink))
                    if similarity >= .966:
                        score = max(score,similarity)
                if score < .92 or not compatible_ink(ink_layout(crop), ink_layout(other_crop)):
                    continue
                # Check colour as well as stroke shape (red/green variants).
                def ink_hist(face):
                    h, w = face.shape[:2]
                    face = face[h//9:h-h//9, w//9:w-w//9]
                    hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
                    return cv2.normalize(cv2.calcHist([hsv], [0], ((hsv[:,:,1]>85)*255).astype(np.uint8), [18], [0,180]), None).ravel()
                if np.linalg.norm(ink_hist(crop)-ink_hist(other_crop)) > .35:
                    continue
                name = other.pattern or '自動-' + hashlib.sha256(other_crop.tobytes()).hexdigest()[:10]
                other.pattern = tile.pattern = name
                other.confidence = tile.confidence = score
                break


def evaluate(result, settings, groups=None, certified=False):
    """Board units use nominal face width/height; half-row offsets work naturally.

    Certification means the user checked face bounds, levels, and all visible
    blockers in this snapshot. A missing blocker can never be disproved from
    bright contour detection alone.
    """
    groups = groups or {}
    result.certified = certified
    result.pairs = []
    tiles = result.tiles
    for tile in tiles:
        tile.state, tile.reason, tile.above = '判定不明', '配置全体が未確認', []
        # Direct human observation of accessibility is independent of numeric
        # layer reconstruction, and is valid only for this unchanged snapshot.
        if tile.visual.get('stock'):
            tile.state, tile.reason = '取れる', '保有マスの牌'
            continue
        if tile.access_confirmed and not certified:
            if tile.pattern is None:
                tile.reason = '空きは手動確認済みですが、柄不明です'
            else:
                tile.state, tile.reason = '取れる', '空きを手動確認済み（この画像のみ）'
            continue
        if settings.auto_pairs and not certified and tile.auto_reason:
            if tile.auto_access == 'free' and tile.pattern is not None:
                tile.state, tile.reason = '取れる', '自動判定: ' + tile.auto_reason
            elif tile.auto_access == 'free':
                tile.reason = '自動で空きを検出しましたが、柄不明です'
            else:
                tile.reason = tile.auto_reason
            continue
        if tile.level is None:
            tile.reason = '段数・上下関係が不明'
            continue
        if not certified:
            continue
        x, y = tile.board_x, tile.board_y
        left = right = False
        ambiguous = False
        for other in tiles:
            if other is tile or other.visual.get('stock'):
                continue
            # An unknown-height face near this tile can be a blocker after
            # projection at an unknown level. Conservatively withhold globally.
            if other.level is None:
                ambiguous = True
                continue
            dx, dy = other.board_x - x, other.board_y - y
            overlap_x = min(x+1, other.board_x+1) - max(x, other.board_x)
            overlap_y = min(y+1, other.board_y+1) - max(y, other.board_y)
            if other.level > tile.level and overlap_x > .025 and overlap_y > .025:
                tile.above.append(other.index)
            if other.level == tile.level:
                if overlap_x > .08 and overlap_y > .08:
                    ambiguous = True  # impossible/conflicting same-level faces
                if overlap_y > .025:
                    left |= -1.08 <= dx <= -.85
                    right |= .85 <= dx <= 1.08
                    if .08 < abs(dx) < .85:
                        ambiguous = True
        if tile.above:
            tile.state, tile.reason = '取れない', f'上の牌: {tile.above}'
        elif left and right:
            tile.state, tile.reason = '取れない', '同じ段の左右が塞がっています'
        elif ambiguous:
            tile.reason = '不明段数または配置の矛盾があります'
        elif tile.pattern is None:
            tile.reason = '柄不明（しきい値未満または候補が拮抗）'
        else:
            tile.state, tile.reason = '取れる', '上が空き、左または右が空いています'
    free = sorted((t for t in tiles if t.state == '取れる' and t.pattern is not None), key=lambda t: (t.board_y, t.board_x, t.index))
    for a, b in combinations(free, 2):
        stock_match = ([b.index, a.pattern, b.pattern] in a.visual.get('stock_matches', ())
                       or [a.index, b.pattern, a.pattern] in b.visual.get('stock_matches', ()))
        if stock_match or groups.get(a.pattern, a.visual.get('match_group', a.pattern)) == groups.get(b.pattern, b.visual.get('match_group', b.pattern)):
            result.pairs.append((a.index, b.index))

    result.raw_pairs = tuple(result.pairs)
    result.match_groups = groups
    if hasattr(result,'stock_wait'):
        del result.stock_wait
    result.candidate_pairs = result.pairs.copy()
    prioritize_pairs(result, settings)


def effective_pair_ranks(settings):
    if settings.pair_ranks is not None:
        ranks = settings.pair_ranks
        if 'clear' not in ranks and 'chain' not in ranks:
            return {'clear':1, 'chain':2, **{k:v+2 if v else 0 for k,v in ranks.items()}}
        return ranks
    stock_first = settings.pair_priority != 'height'
    return {'clear':1, 'chain':2, 'stock': (3 if stock_first else 4) if settings.prioritize_stock else 0,
            'height': (4 if stock_first else 3) if settings.prioritize_height else 0,
            'near': 0}


def stock_pairs(tiles, pairs, capacity):
    """A held tile consumes its match automatically. Keep one slot for the match."""
    held = {t.index for t in tiles if t.visual.get('stock')}
    space = capacity-len(held)
    if space<=0 or any(not t.pattern for t in tiles if t.index in held):
        return []
    mixed = [p for p in pairs if len(held.intersection(p))==1]
    claimed = {i for p in mixed for i in p}
    # A transient held pair must disappear before further input.
    if any(held.issuperset(p) for p in pairs):
        return []
    return [p for p in pairs if held.intersection(p) or
            (space>=2 and claimed.isdisjoint(p))]


def prioritize_pairs(result, settings):
    """Prefer the highest removable tile, then its partner. Keep ties stable."""
    if hasattr(result, 'candidate_pairs'):
        result.pairs = result.candidate_pairs.copy()
    if settings.stock_regions:
        if not hasattr(result,'stock_wait'):
            held = {t.index for t in result.tiles if t.visual.get('stock')}
            result.stock_wait = any(held.issuperset(p) for p in result.pairs)
        result.pairs = [] if result.stock_wait else stock_pairs(result.tiles,result.pairs,settings.stock_capacity)
        result.candidate_pairs = result.pairs.copy()
    if len(result.pairs) < 2:
        return
    stock_ids = {t.index for t in result.tiles if t.visual.get("stock")}
    levels = {}
    for tile in result.tiles:
        level = tile.level if tile.level is not None else tile.visual.get('estimated_layer')
        levels[tile.index] = level if level is not None else -1

    ranks = effective_pair_ranks(settings)
    criteria = sorted((key for key in ('stock','height','near','gain','open','clear','chain','safe') if ranks.get(key, 0)>0),
                      key=ranks.get)
    centers = {t.index: (x+w/2, y+h/2) for t in result.tiles for x,y,w,h in [t.rect]}

    predictions = {}
    if 'gain' in criteria or 'open' in criteria:
        from .memory import forecast
        predictions = forecast(result, getattr(result, 'match_groups', {}))

    def priority(pair):
        gain, opened = predictions.get(tuple(pair), (0,0))
        first, second = (levels[index] for index in pair)
        clear, length, unlocked = getattr(result,'route_scores',{}).get(tuple(pair),(0,0,0))
        safe = int(tuple(pair) not in getattr(result,'danger_pairs',()))
        strategy = getattr(result,'strategy',{}).get(tuple(pair),()) if settings.deeper_strategy else ()
        values = {'safe': (safe,), 'clear': (clear,), 'chain': (length,*strategy,unlocked,getattr(result,'next_choices',{}).get(tuple(pair),0) if settings.deeper_strategy else 0), 'gain': (gain,), 'open': (opened,), 'height': (max(first,second), min(first,second)),
                  'stock': (sum(i in stock_ids for i in pair),),
                  'near': (-math.dist(centers[pair[0]], centers[pair[1]]),)}
        return tuple(values[key] for key in criteria)

    positions = {t.index: (t.board_y, t.board_x, t.index) for t in result.tiles}
    result.pairs.sort(key=lambda pair: tuple(sorted(positions[i] for i in pair)))
    result.pairs.sort(key=priority, reverse=True)
    if settings.disjoint_pairs:
        used = set()
        selected = []
        for pair in result.pairs:
            if used.isdisjoint(pair):
                selected.append(pair)
                used.update(pair)
        result.pairs = selected


def pair_status(result):
    """Explain absence of lines without presenting withheld hints as no moves."""
    if result is None:
        return '画像を読み込み、認識してください。'
    if not result.tiles:
        return '牌の位置候補がありません。盤面範囲と牌サイズを確認してください。'
    if result.pairs:
        source = ('確認した配置' if result.certified else
                  ('画像から空きを自動検出した牌' if any(t.auto_access == 'free' and not t.access_confirmed for t in result.tiles if t.state == '取れる') else '空きを手動確認した牌'))
        return f'{source}から {len(result.pairs)} 組を表示できます。「次のペア」で切り替えます。'
    if not any(t.pattern is not None for t in result.tiles):
        return '線を保留：柄を認識できていません。牌を選んで見本を登録してください。'
    checked = sum(t.access_confirmed for t in result.tiles)
    if any(t.auto_reason for t in result.tiles) and not result.certified and not checked:
        count = sum(t.state == '取れる' for t in result.tiles)
        return f'自動判定中：取れる牌 {count} 枚。同グループの2枚が揃っていないか、表面・側面が曖昧なため保留しています。'
    if not result.certified and not checked:
        return '線を保留：柄は認識していますが、取れるか未確認です。同柄の2枚をそれぞれ選び「取れると確認」を押してください。'
    if not result.certified:
        return f'空きを手動確認した {checked} 枚の中に、柄が確定した同グループの2枚がありません。他の未確認牌は判定を保留しています。'
    if any(t.state == '判定不明' for t in result.tiles):
        return '線を保留：段数・配置の矛盾・柄不明があります。表の「理由」を確認するか、取れる牌を個別に確認してください。'
    return '確認した配置には、同グループの取れる2枚がありません。'


def project(tile, settings):
    if tile.level is not None:
        tile.board_x = (tile.rect[0] - tile.level * settings.layer_dx) / settings.tile_width
        tile.board_y = (tile.rect[1] - tile.level * settings.layer_dy) / settings.tile_height


def region_slices(regions, width, height):
    for x, y, w, h in regions:
        yield (slice(round(y*height), round((y+h)*height)),
               slice(round(x*width), round((x+w)*width)))


def same_face_detail(old, new):
    """Compare interior ink without counting the selection border."""
    if not old.size or old.shape != new.shape:
        return False
    inset = max(2, round(min(old.shape[:2])*.12))
    a, b = old[inset:-inset,inset:-inset], new[inset:-inset,inset:-inset]
    if not a.size:
        return False
    if np.max(cv2.absdiff(a,b)) <= 5:
        return True
    a, b = (cv2.cvtColor(face, cv2.COLOR_BGR2GRAY) for face in (a,b))
    return min(a.std(), b.std()) >= 10 and cv2.matchTemplate(b,a,cv2.TM_CCOEFF_NORMED)[0,0] >= .985


def selection_highlight(reference, image, tiles, ignored_regions):
    """Accept a local tint or outline only while the original face detail remains."""
    if reference.shape != image.shape:
        return False
    height, width = image.shape[:2]
    delta = cv2.absdiff(reference, image).max(axis=2)
    for area in region_slices(ignored_regions, width, height):
        delta[area] = 0
    bounds = cv2.boundingRect((delta > 6).astype(np.uint8))
    left, top, dw, dh = bounds
    if not dw or not dh:
        return False
    for tile in tiles:
        x, y, w, h = map(round, tile.rect)
        pad = max(2, round(min(w,h)*.06))
        if left < x-pad or top < y-pad or left+dw > x+w+pad or top+dh > y+h+pad:
            continue
        roi = np.s_[max(0,y):y+h, max(0,x):x+w]
        if same_face_detail(reference[roi], image[roi]):
            return True
    return False


class StabilityGate:
    """No history of hidden tiles. Changed frames immediately invalidate hints."""
    def __init__(self, settings):
        self.settings = settings
        self.reset()

    def reset(self):
        self.anchor = self.accepted = None
        self.count = 0
        self.fast_gray = None

    def push(self, image, *, fast=False):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        for area in region_slices(self.settings.ignored_regions, width, height):
            gray[area] = 0
        exact = (fast and self.fast_gray is not None and gray.shape == self.fast_gray.shape
                 and cv2.norm(gray, self.fast_gray, cv2.NORM_INF) == 0)
        self.fast_gray = gray if fast else None
        small = cv2.resize(gray, (192, 128))
        def same(a, b):
            if a is None:
                return False
            delta = cv2.absdiff(a, b)
            return (float(delta.mean()) <= self.settings.change_threshold
                    and float(np.mean(delta > 12)) < .0004)
        if same(self.accepted, small):
            self.anchor, self.count = small, 0
            return 'unchanged'
        self.accepted = None
        if not same(self.anchor, small):
            self.anchor, self.count = small, 1
            return 'moving'
        self.count += 1
        required = 2 if exact and self.settings.stable_frames == 3 else self.settings.stable_frames
        if self.count < required:
            return 'moving'
        self.accepted = small.copy()
        return 'ready'
