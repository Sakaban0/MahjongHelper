"""Build speculative queue entries without changing the displayed board."""
from itertools import combinations
from copy import copy

import cv2

from . import planner
from .core import Result, compatible_ink, ink_layout, prioritize_pairs, same_face_detail


def patch(image, tile):
    x,y,w,h = map(round,tile.rect)
    if x < 0 or y < 0 or w < 12 or h < 12 or x+w > image.shape[1] or y+h > image.shape[0]:
        return None
    return image[y:y+h,x:x+w]


def unchanged(reference, current, tile):
    a,b = patch(reference,tile),patch(current,tile)
    return (a is not None and b is not None and same_face_detail(a,b)
            and compatible_ink(ink_layout(a),ink_layout(b)))


def empty(image, tile):
    # Require exposed, dark table felt. A different glyph or a blank white
    # face underneath a removed tile does not prove that the slot is empty.
    crop = patch(image,tile)
    if crop is None:
        return False
    h,w = crop.shape[:2]
    center = crop[h//6:h-h//6,w//6:w-w//6]
    gray = cv2.cvtColor(center,cv2.COLOR_BGR2GRAY)
    return gray.mean() < 140 and cv2.countNonZero(cv2.inRange(gray,170,255)) < .025*gray.size


def verify(reference, image, board, pair, settings):
    return verification_issue(reference,image,board,pair,settings) is None


def verification_issue(reference, image, board, pair, settings):
    from .autoplay import stock_unchanged
    if image.shape != reference.shape:
        return '盤面サイズ変更'
    if not stock_unchanged(reference,image,settings):
        from .settling import tray_effect
        if not tray_effect(reference,image,settings,board.tiles):
            return '保有領域の変化'
    return face_issue(reference,image,board,pair)


def face_issue(reference,image,board,pair):
    lookup = {t.index:t for t in board.tiles}
    for i in reversed(board.require_empty):
        if not empty(image,lookup[i]):
            return '消去位置が空いていない'
    for i in pair:
        if not unchanged(reference,image,lookup[i]):
            return '候補牌の絵柄・位置の変化'
    return None


def extend(board, prefix, reference, current, settings, stopped):
    """Simulate the existing queue, then unlock known side neighbours only."""
    tiles = {t.index:t for t in board.tiles}
    removed = set()
    if reference.shape != current.shape or not prefix:
        return []
    for pair in prefix:
        if any(i not in tiles or tiles[i].visual.get('stock') for i in pair):
            return []
        if removed.isdisjoint(pair):
            removed.update(pair)
    catalog = getattr(board,'match_groups',{})
    def group(t):
        return catalog.get(t.pattern,t.visual.get('match_group',t.pattern))
    held = {group(t) for t in board.tiles if t.visual.get('stock')}
    if settings.stock_regions and (None in held or settings.stock_capacity -
            sum(bool(t.visual.get('stock')) for t in board.tiles) < 2):
        return []
    rules = {}
    for t in board.tiles:
        if stopped():
            return []
        if (not t.pattern or t.index in removed or t.visual.get('stock') or group(t) in held
                or t.above or t.visual.get('higher_blocker') or t.visual.get('overlaps')
                or t.visual.get('complete_face') is False):
            continue
        dep = planner.dependencies(t,board.tiles)
        if dep is None or (dep and dep[0]):
            continue
        rules[t.index] = dep
    checked = {}
    entries = []
    for _ in range(settings.search_depth):
        if stopped():
            return []
        groups = {}
        for i,dep in rules.items():
            if i in removed or (dep and dep[1]-removed and dep[2]-removed):
                continue
            groups.setdefault(group(tiles[i]),[]).append(i)
        candidates = []
        for ids in groups.values():
            for a,b in combinations(ids,2):
                # Never restore an already free pair rejected by the recognizer.
                if not (rules[a] or rules[b]):
                    continue
                for i in (a,b):
                    if i not in checked:
                        checked[i] = unchanged(reference,current,tiles[i])
                if checked[a] and checked[b]:
                    candidates.append((a,b))
        if not candidates:
            break
        projected = Result([t for i,t in tiles.items() if i not in removed],candidates)
        projected.match_groups = catalog
        prioritize_pairs(projected,settings)
        if not projected.pairs:
            break
        pair = projected.pairs[0]
        snapshot = copy(board)
        snapshot.require_empty = tuple(sorted(removed))
        snapshot.reserved_move = False
        snapshot.pairs = snapshot.candidate_pairs = [pair]
        snapshot.routes = {}
        entries.append((tuple(tiles[i] for i in pair),reference,snapshot,{},pair))
        removed.update(pair)
    return entries
