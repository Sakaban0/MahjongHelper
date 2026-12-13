"""Recognize patterned white dragons and separated upper rows on green felt."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .alternate import fit_grid
from . import jade_native


def glyph(crop):
    return _glyph(cv2.resize(crop, (40, 50), interpolation=cv2.INTER_AREA))


def _glyph(face):
    # Only the central ink is used; bevels, debug outlines and drop shadows
    # should not become part of the label.
    return _central_glyph(face[5:-5, 4:-4])


def _pigment(patch):
    if jade_native.lib is not None:
        return jade_native.ink(patch)
    # Saturated byte subtraction matches max(0, 250-colour). The input is
    # BGR, so the debug outline vetoes below are in B,G,R order.
    b,g,r = cv2.split(patch)
    chroma = cv2.max(cv2.max(b,g),r) - cv2.min(cv2.min(b,g),r)
    mask = cv2.inRange(chroma,33,255)
    amber = cv2.inRange(patch,(0,181,236),(145,255,255))
    lime = cv2.inRange(patch,(108,208,0),(162,255,114))
    mask = cv2.bitwise_and(mask,cv2.bitwise_not(cv2.bitwise_or(amber,lime)))
    return cv2.subtract((250,250,250,0),patch,mask=mask).astype(np.float32)


def _normalize(pigment):
    pigment = cv2.GaussianBlur(pigment,(3,3),.8).ravel()
    return pigment / max(1., np.linalg.norm(pigment))


def _central_glyph(patch):
    return _normalize(_pigment(patch))


@lru_cache(maxsize=1)
def references():
    with np.load(Path(__file__).with_name('jade_patterns.npz'),allow_pickle=False) as refs:
        return refs['names'], refs['samples']


def white_dragon(crop):
    return _white_dragon(cv2.resize(crop, (40, 50), interpolation=cv2.INTER_AREA))


def _white_dragon(face):
    if jade_native.lib is not None:
        return bool(jade_native.analyze(face[None])[0][0])
    # Most single probes have no blue ornaments at all. Even the weakest
    # valid frame requires three disjoint corners of three pixels each.
    blue = _blue_pixels(face)
    if cv2.countNonZero(blue.view(np.uint8)) < 9:
        return False
    return bool(_white_flags(face[None],blue[None])[0])


def _blue_pixels(image):
    b,g,r = cv2.split(image.astype(np.int16))
    return (b>r+42)&(b>g+40)


def _white_flags(faces, blue=None):
    # Signed channels avoid overflow. Check the expensive centre statistics
    # only for faces that have both ornaments and a horizontal blue frame.
    n = len(faces)
    if blue is None:
        blue = _blue_pixels(faces.reshape(-1,40,3)).reshape(n,50,40)
    corners = np.array([blue[:,y:y+11,x:x+10].sum(axis=(1,2))
                        for x in (2,28) for y in (2,37)])
    framed = (((corners>=3).sum(axis=0)>=3) |
              ((corners[0]>=8)&(corners[2]>=8)) |
              ((corners[1]>=8)&(corners[3]>=8)))
    if not framed.any():
        return framed
    rows = blue[:,:,8:32].sum(axis=2)
    framed &= (rows[:,:14].max(axis=1)>=6) | (rows[:,-14:].max(axis=1)>=6)
    for i in np.flatnonzero(framed):
        center = faces[i,13:37,10:30]
        framed[i] = (np.mean(blue[i,12:38,10:30])<.015 and
                     (np.ptp(center,axis=2)>35).mean()<.035 and np.median(center)>175)
    return framed


def circle_count(crop):
    """Red and green rows are shared; blue centers distinguish five from six."""
    return _circle_pixels(cv2.resize(crop,(48,60),interpolation=cv2.INTER_AREA).tobytes())


@lru_cache(maxsize=512)
def _circle_pixels(pixels):
    b,g,r = cv2.split(np.frombuffer(pixels,np.uint8).reshape(60,48,3).astype(np.int16))
    red = (r>g+28)&(r>b+28)
    green = (g>r+18)&(g>b+14)
    blue = (b>r+30)&(b>g+26)
    def centers(mask, lo, hi):
        band = mask[lo:hi,3:45].astype(np.uint8)
        _, _, stats, points = cv2.connectedComponentsWithStats(band)
        return sorted(x+3 for (_,_,w,h,area),(x,y) in zip(stats[1:],points[1:])
                      if 5<=w<=16 and 5<=h<=17 and area>=19)
    def two(xs):
        return len(xs)==2 and 7<=xs[0]<=20 and 28<=xs[1]<=42
    if two(centers(red,5,27)) and two(centers(green,34,55)):
        middle = centers(blue,19,42)
        if two(middle):
            return '六筒'
        if len(middle)==1 and 17<=middle[0]<=30:
            return '五筒'

    # In this set the higher-numbered circles form red, blue and green columns.
    def column(mask, x, rows):
        _, _, stats, points = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        ys = sorted(py for (_,_,w,h,area),(px,py) in zip(stats[1:],points[1:])
                    if abs(px-x)<=4 and 7<=w<=15 and 7<=h<=15 and area>=28)
        return len(ys)==len(rows) and all(abs(a-b)<=4 for a,b in zip(ys,rows))
    outer = (14,30,46)
    if column(red,11,outer) and column(green,37,outer):
        if column(blue,24,outer):
            return '九筒'
        if column(blue,24,(22,38)):
            return '八筒'


def expand_stock_face(image, tile, stock_mask):
    """A circular pip can supply the detection rectangle instead of the paper."""
    x, y, w, h = tile.rect
    if w < .91*h:
        return
    pad = round(.48 * w)
    left, top = max(0, x-pad), max(0, y-pad)
    patch = image[top:y+h+pad, left:x+w+pad]
    mask = (patch.min(axis=2) > 230).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        u, v, width, height = cv2.boundingRect(contour)
        a, b = left+u, top+v
        if (.70 < width/height < .88 and w <= width <= w*1.5 and h < height <= h*1.65
                and abs(a+width/2-x-w/2) < .1*w and abs(b+height/2-y-h/2) < .12*h
                and stock_mask[b:b+height, a:a+width].all()):
            tile.rect = (a, b, width, height)
            return


def identify_reviewed_faces(image, tiles, samples):
    for tile in tiles:
        if tile.pattern and not tile.pattern.startswith('自動-'):
            continue
        x, y, w, h = tile.rect
        sample = glyph(image[y:y+h, x:x+w])
        scores = {}
        for name, reference in samples:
            score = float(sample @ reference)
            scores[name] = max(scores.get(name, 0.), score)
        ranked = sorted(scores, key=scores.get, reverse=True)
        name = ranked[0]
        rival = scores[ranked[1]] if len(ranked) > 1 else 0.
        if scores[name] >= .97 and scores[name]-rival >= .065:
            tile.pattern, tile.confidence, tile.runner_up = name, scores[name], rival


def recover_shaded_faces(image, result):
    """Recover partly shaded paper only with a matching face on this board."""
    from .core import Tile
    w, h = map(round, result.face_size)
    originals = [(t.pattern,t.rect) for t in result.tiles
                 if t.pattern and .9*w < t.rect[2] < 1.1*w and .9*h < t.rect[3] < 1.1*h]
    refs = None
    if not originals:
        return
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    contours, _ = cv2.findContours(cv2.inRange(gray, 200, 255), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, a, b = cv2.boundingRect(contour)
        if not (.74*w < a <= w and .77*h < b <= h and x+w <= image.shape[1]
                and y+h <= image.shape[0] and cv2.contourArea(contour) > .54*a*b):
            continue
        if any(abs(t.rect[0]-x) < .45*w and abs(t.rect[1]-y) < .45*h for t in result.tiles):
            continue
        if refs is None:
            refs = [(name,glyph(image[v:v+d,u:u+c])) for name,(u,v,c,d) in originals]
        sample = glyph(image[y:y+h, x:x+w])
        scores = sorted(((float(sample @ ref), name) for name, ref in refs), reverse=True)
        score, name = scores[0]
        rival = max((v for v, label in scores if label != name), default=0.)
        if score < .97 or score-rival < .07:
            continue
        tile = Tile(len(result.tiles)+1, (x,y,w,h), name, score, rival, x/w, y/h)
        tile.auto_access = 'unknown'
        tile.visual['recovered_face'] = True
        tile.auto_reason = '影のある牌面を同柄から復元。上の牌との重なりを確認できず保留'
        result.tiles.append(tile)


def exposed_front_face(image, tile, tiles):
    """A front tile can hide the bottom bevel of the tile behind its top edge."""
    v = tile.visual
    if (tile.auto_access != 'unknown' or not tile.pattern or v.get('higher_blocker')
            or min(v.get('left_background', 0), v.get('right_background', 0)) < .90
            or min(v.get('rim') or [0]) < .95):
        return False
    x, y, w, h = tile.rect
    neighbors = []
    for other in tiles:
        if other is tile:
            continue
        a, b, c, d = other.rect
        if min(x+w, a+c) > max(x, a) and min(y+h, b+d) > max(y, b):
            neighbors.append((a, b, c, d))
    if len(neighbors) != 1:
        return False
    a, b, c, d = neighbors[0]
    if not (.035*w < a-x < .15*w and b < y and 0 < b+d-y <= .12*h
            and .88*w < c < 1.12*w and .85*h < d < 1.12*h):
        return False
    # Across the overlap the rear paper ends in shadow, followed by the
    # continuous bright top rim of the foreground face.
    left, right = x+round(.18*w), x+round(.82*w)
    top = image[y:y+round(.12*h), left:right].min(axis=2)
    margin = max(2, round(.025*h))
    return bool(len(top) >= 2*margin and
                np.mean(top[:margin] < 225) > .85 and
                np.mean(top[-margin:] > 235) > .90)


def visible_step(image, rect, direction):
    """Require a continuous top edge with felt above both levels."""
    if image is None:
        return False
    x,y,w,h = rect
    edge = x if direction < 0 else x+w
    def top(side):
        a,b = sorted((edge+round(side*.16*w),edge+round(side*.32*w)))
        lo,hi = y-round(.08*h), y+round(.18*h)
        if a<0 or b>image.shape[1] or lo<0 or hi>image.shape[0] or b<=a:
            return None
        strip = image[lo:hi,a:b].astype(np.int16)
        paper = (strip.min(axis=2)>165).mean(axis=1) >= .8
        rows = np.flatnonzero(paper[:-2] & paper[1:-1] & paper[2:])
        if not len(rows) or rows[0]<2:
            return None
        blue,green,red = strip[:rows[0]-1].transpose(2,0,1)
        if ((green>red+20)&(green>blue+15)).mean()<.75:
            return None
        return int(rows[0])+lo-y
    inside,outside = top(-direction),top(direction)
    return (inside is not None and outside is not None and abs(inside)<=.04*h
            and .05*h <= outside-inside <= .13*h)


def lower_neighbor(tile, tiles, direction, image=None):
    """Require both the fitted grid and a visible downward step on this side."""
    v = tile.visual
    z, cell = v.get('estimated_layer'), v.get('half_grid')
    if not z or not cell or v.get('higher_blocker') is not False:
        return False
    if v.get('left_blocked' if direction < 0 else 'right_blocked') is not False:
        return False
    x, y, w, h = tile.rect
    found = False
    for other in tiles:
        if other is tile:
            continue
        a, b, c, d = other.rect
        gap = x-a-c if direction < 0 else a-x-w
        if abs(gap) > .30*w or abs(b-y) > .62*h:
            continue
        # An unfitted fragment or a half-row neighbour makes the edge ambiguous.
        level = other.visual.get('estimated_layer')
        grid = other.visual.get('half_grid')
        drop = b-y
        if (level == z-1 and .025*h <= drop < .05*h and
                .05*h <= drop+(d-h)/2 <= .13*h and visible_step(image,tile.rect,direction)):
            drop += (d-h)/2
        if (level is None or level >= z or not grid or
                grid[0] != cell[0]+2*direction or grid[1] != cell[1] or
                not (.85*w <= c <= 1.15*w and .85*h <= d <= 1.15*h) or
                not (.05*h <= drop <= .25*h) or
                abs((a+c/2)-(x+w/2)-direction*w-drop) > .12*w):
            return False
        found = True
    return found


def check_side_evidence(image, tile, tiles):
    """Distinguish exposed felt beyond a pile from paper on its side."""
    x,y,w,h = map(round,tile.rect)
    if not tile.pattern or w<20 or h<24:
        return
    def sample(x0,x1,y0,y1):
        left,right = x+round(x0*w), x+round(x1*w)
        top,bottom = y+round(y0*h), y+round(y1*h)
        if left<0 or top<0 or right>image.shape[1] or bottom>image.shape[0]:
            return None
        return image[top:bottom,left:right]
    def felt(patch):
        if patch is None or not patch.size:
            return False
        b,g,r = patch.astype(float).transpose(2,0,1)
        return np.mean((g>b+20)&(g>r+22))>.92
    def paper(patch):
        return patch is not None and np.mean(patch.min(axis=2)>205)>.55

    blocked = []
    exposed = []
    for direction in (-1,1):
        near = sample(-.32,-.10,.25,.75) if direction<0 else sample(1.10,1.32,.25,.75)
        edge = sample(-.12,-.02,.25,.75) if direction<0 else sample(1.02,1.12,.25,.75)
        far = sample(-.79,-.59,.25,.75) if direction<0 else sample(1.59,1.79,.25,.75)
        # A tall amber side can extend several bevel widths before the felt.
        open_side = felt(near) or (felt(far) and not paper(near) and not paper(edge))
        exposed.append(open_side)
        adjacent = any(abs((a+c-x) if direction<0 else (a-x-w))<.30*w and
                       abs(b-y)<.30*h and .72*h<d<1.3*h for other in tiles
                       if other is not tile for a,b,c,d in [other.rect])
        blocked.append(not open_side and (paper(edge) or (adjacent and (paper(near) or paper(far)))))

    if all(blocked) and tile.auto_access=='free':
        for direction in (-1, 1):
            if lower_neighbor(tile, tiles, direction, image):
                side = '左' if direction < 0 else '右'
                tile.auto_reason = f'{side}隣は段数と牌面のずれから下段と判定'
                return
        tile.auto_access='unknown'
        tile.auto_reason='左右に隣牌の牌面が続くため保留'
    if tile.auto_access=='free' or not any(exposed):
        return
    v=tile.visual
    if v.get('recovered_face'):
        # A recovered outer corner must open to felt both sideways and vertically.
        if not (felt(sample(.2,.8,-.20,-.04)) or felt(sample(.2,.8,1.04,1.20))):
            return
    else:
        neighbors = [other for other in tiles if other is not tile and
                     min(x+w,other.rect[0]+other.rect[2])>max(x,other.rect[0]) and
                     min(y+h,other.rect[1]+other.rect[3])>max(y,other.rect[1])]
        if len(neighbors)!=1 or min(v.get('rim') or [0])<.96:
            return
        a,b,c,d=neighbors[0].rect
        ow=min(x+w,a+c)-max(x,a)
        oh=min(y+h,b+d)-max(y,b)
        if not ((ow<.17*w and oh>.65*h) or (oh<.19*h and ow>.65*w)):
            return
        rim = [sample(.2,.8,.05,.09),sample(.2,.8,.90,.95),
               sample(.05,.10,.2,.8),sample(.90,.95,.2,.8)]
        if any(p is None or np.mean(p.min(axis=2)>235)<.75 for p in rim):
            return
    tile.auto_access='free'
    tile.auto_reason='外側の卓と露出した牌面の縁を確認'


def verify_faces(image, tiles):
    for tile in tiles:
        x,y,w,h = map(round,tile.rect)
        count = circle_count(image[y:y+h,x:x+w])
        if count or tile.pattern in ('五筒','六筒'):
            tile.pattern = count
        if exposed_front_face(image, tile, tiles):
            tile.auto_access = 'free'
            tile.auto_reason = '左右の背景と、奥の牌の手前に続く明るい上縁を確認'
        check_side_evidence(image, tile, tiles)
        if tile.auto_access != 'free':
            continue
        # Half-row neighbours can block either side even without a fitted slot.
        blocked = set()
        for other in tiles:
            if other is tile:
                continue
            a,b,c,d = other.rect
            rows = abs(b-y)/h
            if min(abs(rows),abs(rows-.5))>.04 or not .88*h<d<1.12*h:
                continue
            if abs(a-x-w)<.055*w:
                blocked.add(1)
            if abs(x-a-c)<.055*w:
                blocked.add(-1)
        if (1 in blocked or tile.visual.get('right_blocked')) and (-1 in blocked or tile.visual.get('left_blocked')):
            tile.auto_access = 'unknown'
            tile.auto_reason = '左右の牌面が接しているため保留'


def classify(crop):
    face = cv2.resize(crop, (40, 50), interpolation=cv2.INTER_AREA)
    return _classify_face(face.tobytes())


@lru_cache(maxsize=2048)
def _central_scores(pixels):
    patch = np.frombuffer(pixels, dtype=np.uint8).reshape(40,32,3)
    return references()[1] @ _central_glyph(patch)


@lru_cache(maxsize=2048)
def _classify_face(pixels):
    face = np.frombuffer(pixels, dtype=np.uint8).reshape(50, 40, 3)
    scores = _central_scores(face[5:-5,4:-4].tobytes())
    return _decision(scores, _white_dragon(face))


def _decision(scores, white):
    names, _ = references()
    best = int(scores.argmax())
    strength = float(scores[best])
    rival = float(scores[names != names[best]].max())
    if white:
        corner_score = max(0., float(scores[names == '白'].max()))
        if corner_score < .59:
            return None, True
        return ('白', .941 + .058 * corner_score, 0.), True
    if names[best] != '白' and strength > .88 and strength - rival > .04:
        return (str(names[best]), min(1., strength), rival), True
    return None, strength > .65


@lru_cache(maxsize=128)
def _shifted_faces(pixels):
    """One grid location, up to eight offsets. Cache only immutable results."""
    faces = np.frombuffer(pixels,np.uint8).reshape(-1,50,40,3)
    if jade_native.lib is not None:
        white,pigments = jade_native.analyze(faces,pigment=True)
    else:
        white = _white_flags(faces)
        patches = faces[:,5:-5,4:-4].reshape(-1,32,3)
        pigments = _pigment(patches).reshape(-1,40,32,3)
    samples = references()[1]
    # Convolution must not cross tile boundaries. Preserve the original
    # per-face reduction order for score thresholds and tie-breaking.
    return tuple(_decision(samples @ _normalize(p),flag) for p,flag in zip(pigments,white))


def crosses_face_junction(crop):
    """Two stacked face corners form a gutter ending at a vertical bevel."""
    gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (64, 80),
                      interpolation=cv2.INTER_AREA).astype(np.int16)
    for face in (gray, gray[:, ::-1]):
        for edge in range(17, 48):
            # Bright paper on one side, a sustained bevel shadow on the other.
            contrast = face[:, edge+3] - face[:, edge-4]
            for row in np.flatnonzero((contrast[22:59] > 35)) + 22:
                if np.mean(contrast[row-11:row+12] > 35) < .8:
                    continue
                span = slice(edge+6, min(63, edge+24))
                above, below = face[row-5, span], face[row+5, span]
                gutter = face[row, span]
                if np.mean((np.minimum(above, below) > 200) &
                           (np.minimum(above, below) - gutter > 14)) >= .8:
                    return True
    return False


def _grid_patch(image, rect):
    x,y,w,h = map(round,rect)
    crop = image[y+h//6:y+h-h//6,x+w//6:x+w-w//6]
    if not crop.size:
        return None
    return cv2.resize(crop,(20,24),interpolation=cv2.INTER_AREA)


def _remember_grid(cache, slots, origin, geometry, size, image, full):
    # Only record current observations. Never carry a removed tile forward.
    anchors = {cell:(tuple(t.rect),_grid_patch(image,t.rect) if image is not None else None)
               for cell,t in slots.items()}
    accepted = {id(t) for t in slots.values()}
    extras = {tuple(t.rect): _grid_patch(image,t.rect) for t in full
              if image is not None and id(t) not in accepted}
    cache.jade_grid = (origin.copy(),geometry.copy(),anchors,tuple(size),
                       image.shape if image is not None else None,extras)


def calibrated_grid(full, size, cache, image=None):
    """Reuse a well supported projection, never old tiles or access decisions."""
    if cache is not None:
        cache.grid_reused = False
        cache.grid_matches = 0
    if cache is not None and cache.jade_grid is not None and len(full)>=4:
        _,_,_,old_size,shape,_ = cache.jade_grid
        if (shape != (image.shape if image is not None else None) or
                any(abs(a/b-1) > .05 for a,b in zip(size,old_size))):
            cache.jade_grid = None
    if cache is not None and cache.jade_grid is not None and len(full)>=4:
        origin, geometry, anchors,_,_,extras = cache.jade_grid
        points = np.array([t.rect[:2] for t in full])
        pitch = geometry[:2]/2
        offsets = np.arange(6)[:,None]*geometry[2:]
        raw = (points[:,None]-origin-offsets)/pitch
        errors = np.linalg.norm((raw-np.rint(raw))*pitch,axis=2)
        layers = errors.argmin(axis=1)
        slots = {}
        unchanged = 0
        known_extras = 0
        for i,(tile,z) in enumerate(zip(full,layers)):
            tolerance = max(2.,3.1*geometry[0]/59.4)
            if errors[i,z] >= tolerance:
                # A previously excluded contour is harmless only while the
                # very same pixels remain there. Never assign it a grid cell.
                prior = extras.get(tuple(tile.rect))
                if prior is not None:
                    patch = _grid_patch(image,tile.rect)
                    if patch is not None and cv2.absdiff(prior,patch).mean()<=6:
                        known_extras += 1
                    continue
                # A known anchor may sit just beyond the geometric threshold
                # after one pixel of contour jitter. Require matching ink below.
                if image is None or errors[i,z] >= tolerance+1.5:
                    continue
            x,y = np.rint(raw[i,z]).astype(int)
            cell = (int(z),int(x),int(y))
            if cell in slots:
                break
            matched = False
            if cell in anchors:
                rect,patch = anchors[cell]
                if image is None:
                    matched = rect[:2] == tuple(tile.rect[:2])
                elif (patch is not None and max(abs(a-b) for a,b in zip(rect[:2],tile.rect[:2]))<=2
                      and all(abs(a/b-1)<=.08 for a,b in zip(tile.rect[2:],rect[2:]))):
                    current = _grid_patch(image,rect)
                    matched = current is not None and cv2.absdiff(patch,current).mean()<=6
            if errors[i,z] >= tolerance and not matched:
                continue
            slots[cell] = tile
            unchanged += int(matched)
        else:
            # An unmatched contour can change the best origin after a removal.
            # Refit rather than carrying that uncertainty into the next turn.
            fraction = .65 if image is not None else .8
            if (len(slots)+known_extras==len(full) and len(slots)>=.73*len(full)
                    and unchanged>=max(4,fraction*len(slots))):
                cache.grid_reused = True
                cache.grid_matches = unchanged
                if image is not None:
                    _remember_grid(cache,slots,origin,geometry,size,image,full)
                return slots,origin,geometry
    fitted = fit_grid(full,'jade',size)
    if cache is not None:
        cache.jade_grid = None
        if fitted and (len(fitted[0])==len(full) or
                       (image is not None and len(fitted[0])>=max(9,.73*len(full)))):
            slots,origin,geometry = fitted
            _remember_grid(cache,slots,origin,geometry,size,image,full)
    return fitted


def changed_pixels(previous, image):
    if previous is None or previous[0].shape != image.shape:
        return None
    diff = cv2.absdiff(previous[0],image)
    dirty = cv2.inRange(diff,(0,0,0),(0,0,0)) == 0
    return cv2.integral(dirty.astype(np.uint8))


def read_jade(image,result,settings,cache=None):
    from .core import Tile
    # Inner ornamental frames are smaller than full faces and vote for a
    # different grid phase. First fit only the full-size contours.
    # The score tray has tile-shaped outlines but exposes the dark felt.
    pale = cv2.inRange(image, (151, 151, 151), (255, 255, 255))
    faces = []
    for tile in result.tiles:
        x,y,w,h = tile.rect
        crop = image[y:y+h,x:x+w]
        if crop.size and cv2.countNonZero(pale[y:y+h, x:x+w]) >= .4 * crop.shape[0] * crop.shape[1]:
            tile.index = len(faces)+1
            faces.append(tile)
    result.tiles[:] = faces
    w,h=result.face_size
    full=[t for t in result.tiles if .88*w<t.rect[2]<1.14*w and .88*h<t.rect[3]<1.14*h]
    fitted=calibrated_grid(full,result.face_size,cache if settings.lock_method else None,
                           image if settings.board_history else None)
    if fitted is None:
        return False
    slots,origin,geometry=fitted
    pitch,offset=geometry[:2]/2,geometry[2:]
    width,height=np.rint(geometry[:2]*.98).astype(int)
    planes=range(max(z for z,_,_ in slots)+1)
    grid=np.array([(x,y) for _,x,y in slots])
    left,top=grid.min(axis=0)-2
    right,bottom=grid.max(axis=0)+2
    candidates=[]
    # Each grid plane probes many overlapping rectangles of the same size.
    counts = cv2.integral(pale // 255)
    minimum = .45 * (width * height)
    local = cache is not None and settings.differential
    previous = cache.jade_scan if local else None
    changes = changed_pixels(previous,image)
    old = previous[1] if changes is not None else {}
    probes = {}
    step = max(1, round(width / 58))
    # Project all half-tile grid positions together, retaining x/y tie order.
    cells = np.mgrid[left:right+1, top:bottom+1].reshape(2, -1).T
    positions = origin + pitch * cells
    for z in planes:
        points = np.rint(positions + z * offset).astype(int)
        u,v = points.T
        inside = (u >= 0) & (v >= 0) & (u+width <= image.shape[1]) & (v+height <= image.shape[0])
        u,v = points[inside].T
        pixels = counts[v+height,u+width] - counts[v,u+width] - counts[v+height,u] + counts[v,u]
        visible = np.flatnonzero(inside)[pixels >= minimum]
        for x,y,u,v in np.column_stack((cells[visible], points[visible])).tolist():
            crop = image[v:v+height,u:u+width]
            # The dirty area includes every shifted crop, even for misses.
            probe = (u,v,width,height)
            if changes is not None and probe in old:
                margin = step if old[probe][1] else 0
                x0,y0 = max(0,u-2*margin),max(0,v-3*margin)
                x1,y1 = min(image.shape[1],u+width+margin),min(image.shape[0],v+height+margin)
                dirty = changes[y1,x1]-changes[y1,x0]-changes[y0,x1]+changes[y0,x0]
            else:
                dirty = True
            if not dirty:
                matched, extended = old[probe]
                cache.reused_probes += 1
            else:
                # Contours include one or two bevel pixels. Locate the printed
                # face locally without changing its estimated board cell.
                matched, plausible = classify(crop)
                extended = plausible and (matched is None or matched[1] < .98 or matched[0] == '白')
                if extended:
                    offsets = []
                    faces = []
                    for dx,dy in ((-1,-1),(0,-2),(-1,-2),(-2,-2),(-2,-3),(1,-2),(1,0),(0,1)):
                        a,b=u+dx*step,v+dy*step
                        if a<0 or b<0 or a+width>image.shape[1] or b+height>image.shape[0]:
                            continue
                        offsets.append((dx,dy))
                        faces.append(cv2.resize(image[b:b+height,a:a+width],(40,50),
                                                interpolation=cv2.INTER_AREA).tobytes())
                    matches = _shifted_faces(b''.join(faces)) if faces else ()
                    for (dx,dy),(shifted,_) in zip(offsets,matches):
                        if shifted:
                            shifted=(shifted[0],shifted[1]-.001*(abs(dx)+abs(dy)),shifted[2])
                        if shifted and (matched is None or shifted[1]>matched[1]):
                            matched=shifted
            if local:
                probes[probe] = (matched, extended)
            if matched and (matched[1]>.91 or (z,x,y) in slots):
                candidates.append((matched,(z,x,y),(int(u),int(v),int(width),int(height))))
    if local:
        cache.jade_scan = (image.copy(),probes)
    used=set()
    manual={entry['id'] for entry in settings.templates if not entry['id'].startswith('自動-')}
    for (name,score,rival),key,rect in sorted(candidates,key=lambda item:-item[0][1]):
        u,v,w,h=rect
        t=slots.get(key)
        if any(n.index in used and abs(n.rect[0]-u)<.35*w and abs(n.rect[1]-v)<.32*h for n in result.tiles):
            continue
        if t is None:
            nearby=[o for o in result.tiles if abs(o.rect[0]+o.rect[2]/2-u-w/2)<w*.28
                    and abs(o.rect[1]+o.rect[3]/2-v-h/2)<h*.28]
            if len(nearby)>1 or (nearby and nearby[0].index in used):
                continue
            if not nearby and name == '白' and crosses_face_junction(image[v:v+h, u:u+w]):
                continue
            t=nearby[0] if nearby else Tile(len(result.tiles)+1,rect,board_x=u/w,board_y=v/h)
            if not nearby:
                result.tiles.append(t)
            # A recovered frame supersedes its own contour-based placement.
            for old in list(slots):
                if slots[old] is t:
                    del slots[old]
            slots[key]=t
        if t.index in used:
            continue
        used.add(t.index)
        if t.pattern not in manual:
            t.pattern,t.confidence,t.runner_up=name,score,rival
        t.rect=rect
    # A partly covered neighbour can retain its upper-left corner even when
    # its visible rectangle is too small to fit as a playable face.
    blockers = set(slots)
    fitted_ids = {id(tile) for tile in slots.values()}
    for neighbor in result.tiles:
        u,v,w,h = neighbor.rect
        if id(neighbor) in fitted_ids or not (.72*width <= w <= 1.12*width
                and .72*height <= h <= 1.12*height):
            continue
        fits = []
        for layer in planes:
            cell = np.rint(([u,v]-origin-layer*offset)/pitch).astype(int)
            error = np.linalg.norm(([u,v]-origin-layer*offset-cell*pitch)/geometry[:2])
            fits.append((error, (layer, int(cell[0]), int(cell[1]))))
        fits.sort()
        if fits[0][0] <= .035 and (len(fits)==1 or fits[1][0]-fits[0][0] >= .02):
            key = fits[0][1]
            blockers.add(key)
            z,x,y = key
            # A higher right neighbour can clip the face width. Only restore
            # an existing, confidently identified tile at a unique grid cell.
            if (z>0 and key not in slots and .88*width <= w < .96*width
                    and .96*height <= h <= 1.06*height and u+width<=image.shape[1]
                    and neighbor.pattern and not neighbor.pattern.startswith('自動-')
                    and neighbor.confidence >= .9 and min(neighbor.visual.get('rim') or [0])>=.95
                    and (z+1,x+2,y) in slots and visible_step(image,neighbor.rect,-1)):
                right = slots[z+1,x+2,y]
                a,b,c,d = right.rect
                if (0 <= a-u-w <= .06*width and .04*height <= v-b <= .12*height
                        and not any(abs(o.rect[0]+o.rect[2]-u)<.25*width and
                                    abs(o.rect[1]-v)<.65*height for o in result.tiles if o is not neighbor)):
                    neighbor.visual['restored_width'] = int(w)
                    neighbor.rect = (u,v,int(width),h)
                    slots[key] = neighbor

    for (z,x,y),t in slots.items():
        above=any(k>z and abs(a-x)<2 and abs(b-y)<2 for k,a,b in slots)
        if t.pattern == '白':
            # A darkened dragon with an upper face intruding into its painted
            # corners cannot be certified free from a nominal grid gap.
            u,v,w,h=t.rect
            center=image[v+h//4:v+3*h//4,u+w//4:u+3*w//4]
            def intrudes(other):
                a,b,c,d=other.rect
                shared_w=max(0,min(u+w,a+c)-max(u,a))
                shared_h=max(0,min(v+h,b+d)-max(v,b))
                return shared_w*shared_h>.05*w*h
            if np.median(center)<248:
                above |= any(k>z and intrudes(other) for (k,_,_),other in slots.items())
        def side_blocked(side):
            # A detected face can miss the grid fit (especially unlabelled
            # winds/characters). Its measured edge is still a blocker.
            u,v,w,h = t.rect
            for neighbor in result.tiles:
                if neighbor is t:
                    continue
                nu,nv,nw,nh = neighbor.rect
                edge_gap = nu-(u+w) if side==1 else u-(nu+nw)
                if abs(edge_gap)<=.09*w and abs(nv-v)<=.045*h and .85*h<nh<1.16*h:
                    return True
            if z == 0:
                # No lower supporting layer is expected at the base phase.
                # Withhold a free side if pale tile paper fills the space
                # immediately beyond its bevel, even without a fitted slot.
                edge = u+w if side==1 else u
                a,b = sorted((edge+round(side*.10*w),edge+round(side*.20*w)))
                strip = image[v+round(.24*h):v+round(.76*h),max(0,a):max(0,b)]
                if strip.size and (strip.min(axis=2)>155).mean()>.48:
                    return True
            return any(abs(b-y)<2 and ((k==z and (a-x)*side==2) or
                      (k>z and 1<=(a-x)*side<=3)) for k,a,b in blockers)
        left_blocked=side_blocked(-1)
        right_blocked=side_blocked(1)
        free=not above and not (left_blocked and right_blocked)
        t.visual.update(estimated_layer=z, half_grid=[x,y], left_blocked=left_blocked,
                        right_blocked=right_blocked, higher_blocker=above)
        t.auto_access='free' if free else 'unknown'
        t.auto_reason=('配置から上と片側の空きを検出' if free else
                       '上に牌があるか、左右が塞がっている可能性があります')
    return True
