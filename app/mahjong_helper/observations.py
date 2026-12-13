
import cv2
from .core import region_slices
from . import autoplay


def stable(frame,local,scene,settings,now):
    # A thumbnail can veto a shortcut. Only full resolution can enable it.
    evidence = getattr(frame,'evidence',None)
    if evidence is None or scene.mask is None:
        return None
    start,end,prior,deltas = evidence
    image = frame.image
    if (start <= local.start or not .032 <= end-start <= .075 or not 0 <= now-end <= .075 or now-start > .10
            or prior.shape!=image.shape or not deltas):
        return None
    for change in deltas:
        delta = change.copy()
        for area in region_slices(settings.ignored_regions,96,64):
            delta[area] = 0
        if cv2.norm(delta,cv2.NORM_INF)>35:
            return None
    # All known tiles, their neighbours, newly uncovered positions and stock.
    h,w = image.shape[:2]
    diff = cv2.absdiff(image,prior)
    for area in region_slices(settings.ignored_regions,w,h):
        diff[area] = 0
    if not cv2.norm(diff,cv2.NORM_INF):
        return 'WGC受信時の安定確認'
    mask = scene.mask.copy()
    for x,y,r,b in local.rects:
        mask[y:b,x:r] = 255
    # Light objects and strong changes anywhere still block the shortcut.
    if cv2.norm(diff,cv2.NORM_INF)>35:
        return None
    changed = cv2.bitwise_not(cv2.inRange(diff,(0,)*3,(0,)*3))
    if cv2.countNonZero(changed)>.02*w*h:
        return None
    dark = cv2.inRange(cv2.max(prior,image),(0,)*3,(110,)*3)
    if cv2.countNonZero(cv2.subtract(changed,cv2.subtract(dark,mask))):
        return None
    return 'WGC牌周辺一致・背景変化のみ'


def stock_due(provider,hwnd,settings,match,timing,now):
    started,reference,board,taken,partner = match
    if now>=started+.8 or now>=timing.next_stock+.045:
        return True
    if now<started+.032:
        return now>=timing.next_stock
    hint = provider.hint(hwnd,settings,started)
    if hint is None:
        return now>=timing.next_stock
    stamp,image = hint
    if getattr(timing,'last_hint',None)==(started,stamp):
        return False
    timing.last_hint = started,stamp
    return autoplay.remaining_stock(reference,image,settings,board,taken,partner) is not None


def retry_blocked(provider,hwnd,settings,entry,observation,now):
    stamp,previous,pair = observation
    _,reference,board,_,selected = entry
    if tuple(selected)!=pair or not 0<=now-stamp<.10:
        return False
    hint = provider.hint(hwnd,settings,stamp)
    if hint is None or hint[1].shape!=previous.shape:
        return False
    image = hint[1]
    areas = list(region_slices(settings.stock_regions,*image.shape[:2][::-1]))
    if hasattr(board,'require_empty'):
        for tile in board.tiles:
            if tile.index in board.require_empty:
                x,y,w,h = map(round,tile.rect)
                areas.append((slice(y,y+h),slice(x,x+w)))
    return bool(areas) and all(previous[a].size and
        cv2.norm(previous[a],image[a],cv2.NORM_INF)==0 for a in areas)
