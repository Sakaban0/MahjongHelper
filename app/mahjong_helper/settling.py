"""Local motion evidence and isolated, disposable recognition snapshots."""
import copy
from pathlib import Path

import cv2
import numpy as np

from .core import region_slices, same_face_detail
from .autoplay import stock_unchanged


def equal_pixels(a,b,settings):
    if a.shape != b.shape:
        return False
    if not settings.ignored_regions:
        return cv2.norm(a,b,cv2.NORM_INF) == 0
    diff = cv2.absdiff(a,b)
    for area in region_slices(settings.ignored_regions,*a.shape[:2][::-1]):
        diff[area] = 0
    return not diff.any()


def motion(previous, current, settings, rects, shape):
    # The gate's thumbnails already have ignored pixels zeroed.
    if previous is None or current is None or previous.shape != current.shape:
        return '初回サンプル', ()
    h,w = current.shape
    delta = cv2.absdiff(previous,current)
    changed = delta > 12
    if not changed.any():
        return '微小な明度変化', ()
    counts = changed.reshape(8,h//8,8,w//8).sum(axis=(1,3))
    zones = [(int(x),int(y)) for y,x in np.argwhere(counts >= 2)]
    areas = np.zeros_like(current)
    for x,y,r,b in rects:
        areas[y*h//shape[0]:1+b*h//shape[0],x*w//shape[1]:1+r*w//shape[1]] = 1
    for area in region_slices(settings.stock_regions,w,h):
        areas[area] = 2
    return ('盤面その他の変化','取得牌周辺の変化','保有領域の変化')[
        np.bincount(areas[changed]).argmax()], zones


class LocalCheck:
    def __init__(self, generation, start, image, tiles):
        self.token, self.start, self.before = generation,start,image
        self.tiles = [tuple(map(round,t.rect)) for t in tiles]
        h,w = image.shape[:2]
        self.rects = [(max(0,x-a//2),max(0,y-b//2),min(w,x+a+a//2),min(h,y+b+b//2))
                      for x,y,a,b in self.tiles]
        self.previous = None

    def sample(self, image, settings, started):
        if not 0 <= started-self.start < .70 or image.shape != self.before.shape:
            return None
        if len(self.tiles) != 2 or not stock_unchanged(self.before,image,settings):
            self.previous = None
            return None
        for x,y,w,h in self.tiles:
            if not (0 <= x < x+w <= image.shape[1] and 0 <= y < y+h <= image.shape[0]):
                return None
            crop = (slice(y,y+h),slice(x,x+w))
            if same_face_detail(self.before[crop],image[crop]):
                self.previous = None
                return None
        prior,self.previous = self.previous,(started,image)
        if prior is None or not .032 <= started-prior[0] <= .16:
            return 'first'
        for x,y,r,b in self.rects:
            if cv2.norm(prior[1][y:b,x:r],image[y:b,x:r],cv2.NORM_INF):
                return 'moving'
        return 'stable'


def fork_cache(cache, settings, base):
    # Never copy a native change-notification handle or consume the live watch.
    spare = copy.copy(cache)
    spare.template_watch = spare.prepared = None
    spare = copy.deepcopy(spare)
    if settings.templates and cache.template_watch is not None and cache.prepared:
        from .template_watch import TemplateWatch
        guard = TemplateWatch({(Path(base).absolute()/t['path']).parent for t in settings.templates})
        if cache.template_watch.unchanged() and guard.unchanged():
            spare.template_watch = guard
            spare.prepared = cache.prepared
        else:
            guard.close()
    return spare


def heatmap(image, zones):
    """The 8x8 cells correspond to the same coordinates as AutoMeter.details."""
    out = image.copy()
    h,w = out.shape[:2]
    peak = max(zones.values(),default=0)
    for (x,y),count in zones.items():
        if not count or not peak:
            continue
        left,right = x*w//8,(x+1)*w//8
        top,bottom = y*h//8,(y+1)*h//8
        part = out[top:bottom,left:right]
        if not part.size:
            continue
        level = count/peak
        color = (0,int(225*(1-level)),255)
        layer = np.full_like(part,color)
        cv2.addWeighted(part,.85-.34*level,layer,.15+.34*level,0,part)
        cv2.rectangle(out,(left,top),(right-1,bottom-1),color,2)
        scale = max(.36,min(1.,w/1500))
        for c,n in [((0,0,0),4),((255,255,255),1)]:
            cv2.putText(out,str(count),(left+4,top+int(25*scale)),cv2.FONT_HERSHEY_SIMPLEX,scale,c,n,cv2.LINE_AA)
    return out


def tray_effect(before, current, settings, tiles):
    # A changed glyph on occupied paper is not background animation.
    from .autoplay import same_tray
    if not same_tray(before,current,settings,tiles):
        return False
    for tile in tiles:
        if tile.visual.get('stock'):
            x,y,w,h = map(round,tile.rect)
            a,b = before[y:y+h,x:x+w],current[y:y+h,x:x+w]
            if not a.size or cv2.norm(a,b,cv2.NORM_INF)>12:
                return False
    for area in region_slices(settings.stock_regions,*current.shape[:2][::-1]):
        a,b = before[area],current[area]
        if not a.size:
            return False
        change = cv2.inRange(cv2.absdiff(a,b),(0,)*3,(12,)*3)
        bright = cv2.inRange(cv2.max(a,b),(135,)*3,(255,)*3)
        if cv2.countNonZero(cv2.bitwise_and(bright,cv2.bitwise_not(change))):
            return False
    return True


class Scene:
    """Compare independent stock and board evidence after an automatic pair."""
    def __init__(self, original, tiles):
        self.original = original
        self.tiles = tuple(tiles)
        self.previous = self.mask = self.prior_spots = None
        self.paths = []
        self.ready = False

    def observe(self, image, settings):
        # Never paint over a recognised face, newly exposed paper, or shadow edge.
        h,w = image.shape[:2]
        if self.mask is None:
            self.mask = np.zeros((h,w),np.uint8)
            for t in self.tiles:
                x,y,a,b = map(round,t.rect)
                pad = max(4,min(a,b)//5)
                cv2.rectangle(self.mask,(x-pad,y-pad),(x+a+pad,y+b+pad),255,-1)
            for area in region_slices(settings.stock_regions+settings.ignored_regions,w,h):
                self.mask[area] = 255
        self.paths = []
        previous,self.previous = self.previous,image
        stock = 'same'
        if not stock_unchanged(self.original,image,settings):
            stock = 'effect' if tray_effect(self.original,image,settings,self.tiles) else 'changed'
        self.ready = False
        if previous is not None:
            if cv2.norm(previous,image,cv2.NORM_INF) == 0:
                self.ready = True
                if stock != 'effect':
                    return image,stock,False
            # Compare the physical board independently of the tray.
            board_delta = cv2.absdiff(previous,image)
            for area in region_slices(settings.stock_regions+settings.ignored_regions,w,h):
                board_delta[area] = 0
            self.ready = cv2.norm(board_delta,cv2.NORM_INF) <= 4
        frame = image
        if stock == 'effect':
            frame = image.copy()
            for area in region_slices(settings.stock_regions,w,h):
                frame[area] = self.original[area]
        # Track newly visible compact light patches in the gap leading to the tray.
        # Movement only postpones speculative work. Never treat a moving face as free.
        flying = False
        if settings.stock_regions:
            paper = cv2.inRange(image,(150,)*3,(255,)*3)
            paper = cv2.subtract(paper,self.mask)
            spots = []
            pitch = max(12,settings.tile_width)
            for contour in cv2.findContours(paper,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                x,y,a,b = cv2.boundingRect(contour)
                if a*b >= .14*pitch*pitch and max(a,b) < 2.5*pitch:
                    cx,cy = x+a/2,y+b/2
                    spots.append((cx,cy))
            for cx,cy in spots:
                if any(abs(cx-ox)+abs(cy-oy) < .10*pitch for ox,oy in self.prior_spots or ()):
                    continue
                for u,v,r,s in settings.stock_regions:
                    goal = ((u+r/2)*w,(v+s/2)*h)
                    for ox,oy in self.prior_spots or ():
                        if any(abs(x-ox)+abs(y-oy) < .10*pitch for x,y in spots):
                            continue
                        if (.10*pitch < np.hypot(cx-ox,cy-oy) < 4*pitch and
                                np.hypot(cx-goal[0],cy-goal[1])+.06*pitch < np.hypot(ox-goal[0],oy-goal[1])):
                            flying = True
                            # One-frame constant velocity extrapolation, bounded to the image.
                            self.paths.append((cx,cy,max(0,min(w-1,2*cx-ox)),max(0,min(h-1,2*cy-oy))))
                            break
            self.prior_spots = spots
        if previous is not None and stock != 'changed' and not flying and not self.ready:
            # Suppress only small dark-background differences, with a strict
            # area limit. Keep full-size frames for the recognizer and clicks.
            dark = cv2.inRange(cv2.max(self.original,image),(0,)*3,(110,)*3)
            dark = cv2.subtract(dark,self.mask)
            delta = cv2.absdiff(self.original,image)
            quiet = cv2.inRange(delta,(0,)*3,(35,)*3)
            delta = cv2.cvtColor(delta,cv2.COLOR_BGR2GRAY)
            diff = cv2.bitwise_and(cv2.bitwise_and(dark,quiet),cv2.compare(delta,0,cv2.CMP_GT))
            if 0 < cv2.countNonZero(diff) < .012*h*w:
                if frame is image:
                    frame = image.copy()
                cv2.copyTo(self.original,diff,frame)
        return frame,stock,flying


def compare_draft(before, current, settings, tiles):
    """Compare independent regions and classify the first unsafe difference."""
    if current.shape != before.shape:
        return '画像サイズ変更'
    delta = cv2.absdiff(before,current)
    h,w = before.shape[:2]
    for area in region_slices(settings.ignored_regions,w,h):
        delta[area] = 0
    tray = False
    for area in region_slices(settings.stock_regions,w,h):
        tray |= bool(delta[area].any())
        delta[area] = 0
    if not delta.any():
        return '保有のみ' if tray else '一致'
    for t in tiles:
        if t.visual.get('stock'):
            continue
        x,y,a,b = map(round,t.rect)
        if delta[max(0,y):y+b,max(0,x):x+a].any():
            return '牌面と保有の変化' if tray else '牌面変化'
    return '牌周辺と保有の変化' if tray else '牌周辺変化'
