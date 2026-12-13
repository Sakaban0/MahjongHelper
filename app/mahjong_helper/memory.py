"""Conservative cues for the current board. Never synthesize a clickable tile."""
from itertools import combinations
import cv2
import numpy as np


def bridge_gaps(image, tiles):
    base = [t for t in tiles if t.visual.get('estimated_layer') == 0 and t.visual.get('half_grid')]
    for a, b in combinations(base, 2):
        if a.rect[0] > b.rect[0]:
            a, b = b, a
        x, y, w, h = a.rect
        u, v, s, d = b.rect
        col, row = a.visual['half_grid']
        if (b.visual['half_grid'] != [col+4, row] or abs(y-v) > .04*h
                or abs(w-s) > .1*w or abs(h-d) > .1*h or not .91*w < u-x-w < 1.09*w):
            continue
        if not any(t.auto_access == 'free' and t.visual.get(side+'_blocked')
                   for t, side in ((a, 'left'), (b, 'right'))):
            continue
        # A half-row step leaves felt above the missing face and a horizontal rim.
        left, right = x+w, u
        if any(left < t.rect[0]+t.rect[2]/2 < right and abs(t.rect[1]-y)<.8*h
               for t in tiles if t is not a and t is not b):
            continue
        patch = image[y:y+h, left:right]
        if patch.shape[0] != h or min(h, right-left) < 20:
            continue
        inset = round(.1*w)
        center = patch[:, inset:-inset]
        blue, green, red = cv2.split(center.astype(np.int16))
        felt = (green > red+20) & (green > blue+18)
        bright = center.min(axis=2) > 205
        if felt[round(.14*h):round(.42*h)].mean() < .90 or bright[round(.56*h):].mean() < .54:
            continue
        edges = np.flatnonzero(bright.mean(axis=1) > .86)
        if not len(edges) or not .465 <= edges[0]/h <= .545:
            continue
        rim = patch[edges[0]+round(.07*h):round(.92*h)].min(axis=2)
        if min((rim[:, :inset]>190).mean(), (rim[:, -inset:]>190).mean()) < .67:
            continue
        for t, side in ((a,'right'), (b,'left')):
            t.visual[side+'_blocked'] = True
            t.visual['gap_blocker'] = [int(left), int(y+edges[0]), int(right-left), int(h)]
            if t.visual.get('left_blocked') and t.visual.get('right_blocked') and t.auto_access == 'free':
                t.auto_access = 'unknown'
                t.auto_reason = '半マスずれた未検出牌の上縁を確認し、左右が塞がるため保留'


def remember(cache, image, tiles):
    """Use only repeated observations, unchanged pixels and unchanged scale."""
    from .core import intersection, image_key
    old = cache.history
    # Discard stale evidence after a shuffle or a new game, even when
    # a few faces happen to survive at the same coordinates.
    if old:
        surviving = 0
        for rect, record in old.items():
            x,y,w,h = rect
            surviving += image_key(image[y:y+h,x:x+w]) == record[0]
        if surviving * 2 < len(old):
            old = {}
    fresh = {}
    for t in tiles:
        x,y,w,h = t.rect
        if not t.visual.get('complete_face') or t.visual.get('stock'):
            continue
        key = tuple(t.rect)
        digest = image_key(image[y:y+h,x:x+w])
        prior = old.get(key)
        if prior and prior[0] == digest and prior[3] >= 2:
            if (not t.pattern or t.confidence < .80) and prior[1] and prior[1] != t.pattern:
                t.visual['history_pattern'] = prior[1]
                # A conflict is not sufficient evidence to click a different face.
                t.auto_access = 'unknown'
                t.auto_reason = '同じ牌面で過去の柄と一致しないため保留'
            if t.visual.get('estimated_layer') is None and prior[2] is not None:
                t.visual['estimated_layer'] = prior[2]
                t.visual['history_layer'] = True
        pattern = t.pattern if t.confidence >= .9 else None
        level = None if t.visual.get('history_layer') else t.visual.get('estimated_layer')
        record = (digest, pattern, level)
        fresh[key] = (*record, prior[3]+1 if prior and prior[:3] == record else 1)
    for rect, (digest, pattern, level, count) in old.items():
        if count < 2 or rect in fresh or level is None:
            continue
        x,y,w,h = rect
        if image_key(image[y:y+h,x:x+w]) != digest or any(
                intersection(rect, t.rect) > .45*w*h for t in tiles):
            continue
        for t in tiles:
            if t.auto_access != 'free' or t.visual.get('estimated_layer') != level:
                continue
            a,b,c,d = t.rect
            if abs(abs(a-x)-w) > .08*w or abs(b-y) > .56*h:
                continue
            side = 'right' if a > x else 'left'
            if t.visual.get(side+'_blocked'):
                t.visual['history_blocker'] = list(rect)
                t.auto_access = 'unknown'
                t.auto_reason = '直前まで同じ段にあった隣牌の画像が残るため保留'
    cache.history = fresh


def forecast(result, groups):
    """One move, only visible neighbours whose fitted blockers are known."""
    tiles = [t for t in result.tiles if t.visual.get('half_grid') and
             t.visual.get('estimated_layer') is not None and not t.visual.get('stock')]
    dependencies = []
    for t in tiles:
        v = t.visual
        if (t.state == '取れる' or not t.pattern or v.get('higher_blocker') or
                not v.get('left_blocked') or not v.get('right_blocked') or
                v.get('gap_blocker') or v.get('history_blocker')):
            continue
        x,y = v['half_grid']
        sides = [set(),set()]
        for other in tiles:
            a,b = other.visual['half_grid']
            if (abs(a-x)==2 and abs(b-y)<2 and
                    other.visual['estimated_layer']==v['estimated_layer']):
                sides[int(a>x)].add(other.index)
        if all(sides):
            dependencies.append((t, sides))
    if result.certified:
        flat = [t for t in result.tiles if t.level == 0 and not t.visual.get('stock')]
        for t in flat:
            if t.state != '取れない' or t.above or not t.pattern:
                continue
            sides = [set(),set()]
            for other in flat:
                dx = other.board_x-t.board_x
                if .85 <= abs(dx) <= 1.08 and abs(other.board_y-t.board_y)<.975:
                    sides[int(dx>0)].add(other.index)
            if all(sides):
                dependencies.append((t,sides))
    free = [t for t in result.tiles if t.state=='取れる' and t.pattern]
    def group(t):
        return groups.get(t.pattern, t.visual.get('match_group', t.pattern))
    scores = {}
    for pair in result.pairs:
        used = set(pair)
        opened = [t for t,sides in dependencies if any(s <= used for s in sides)]
        counts = {}
        for t in free:
            if t.index not in used:
                counts[group(t)] = counts.get(group(t),0)+1
        gained = 0
        for t in opened:
            key = group(t)
            gained += counts.get(key,0) % 2
            counts[key] = counts.get(key,0)+1
        scores[tuple(pair)] = (gained,len(opened))
    return scores
