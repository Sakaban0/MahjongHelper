"""Short-lived predictions. Only confirmed frames can publish moves."""
from collections import Counter
from .core import region_slices, same_face_detail
from .attempts import face
import cv2


def group(board, tile):
    return getattr(board,'match_groups',{}).get(tile.pattern,tile.visual.get('match_group') or tile.pattern)


def stock(board):
    return Counter(group(board,t) for t in board.tiles if t.visual.get('stock'))


class Projection:
    def __init__(self, board, targets, reference, capacity, now, previous=None):
        self.reference = reference
        self.started = now
        self.sample = None
        self.before = stock(board)
        self.expected = self.before.copy()
        self.sent = tuple(targets)
        self.removed = {t.index for t in targets}
        self.valid = all(self.before) and all(n == 1 for n in self.before.values())
        if previous is not None and previous.reference is reference:
            self.valid &= previous.valid and previous.expected == self.before
            self.valid &= self.removed.isdisjoint(previous.removed)
            self.removed.update(previous.removed)
        for tile in targets:
            name = group(board,tile)
            if not name or self.expected.total() >= capacity:
                self.valid = False
                break
            if self.expected[name]:
                del self.expected[name]
            else:
                self.expected[name] = 1
        self.neutral = (self.valid and len(targets)==2 and self.expected == self.before
                        and group(board,targets[0]) not in self.before)
        self.survivors = tuple(t for t in board.tiles if not t.visual.get('stock')
                               and t.index not in self.removed)

    def gone(self, current):
        if self.reference.shape != current.shape:
            return False
        for tile in self.sent:
            x,y,w,h = map(round,tile.rect)
            if not (0 <= x < x+w <= current.shape[1] and 0 <= y < y+h <= current.shape[0]):
                return False
            if same_face_detail(face(self.reference,tile),face(current,tile)):
                return False
        return True

    def allowed(self, board, selected, reference, current, settings, now):
        if (not self.neutral or self.reference is not reference or not 0 <= now-self.started < .65
                or self.expected != stock(board) or self.removed.intersection(selected)
                or settings.stock_capacity-self.expected.total() < 2):
            return False
        available = {t.index:t for t in self.survivors}
        if not all(i in available for i in selected):
            return False
        names = {group(board,available[i]) for i in selected}
        return (len(names)==1 and all(names) and not names.intersection(self.expected)
                and self.gone(current))

    def preview(self, current, settings, scene):
        if not self.neutral or not self.gone(current):
            return None
        # Start from current pixels so exposed faces are never guessed. Restore
        # only predicted empty flight paths and the expected unchanged tray.
        out = current.copy()
        for area in region_slices(settings.stock_regions,*current.shape[:2][::-1]):
            out[area] = self.reference[area]
        for x,y,nx,ny in scene.paths:
            radius = max(settings.tile_width,settings.tile_height)
            left,top = max(0,int(min(x,nx)-radius)),max(0,int(min(y,ny)-radius))
            right,bottom = int(max(x,nx)+radius),int(max(y,ny)+radius)
            area = (slice(top,bottom),slice(left,right))
            source = self.reference[area]
            if source.size:
                mask = cv2.subtract(cv2.inRange(source,(0,)*3,(115,)*3),scene.mask[area])
                cv2.copyTo(source,mask,out[area])
        return out


def reuse_faces(dest, source):
    # The recognizer indexes these two caches by exact input digest + settings.
    # Do not merge layout, access, held slots, history or match decisions.
    if dest.signature != source.signature:
        return 0
    added = 0
    for field in ('faces','inner_faces'):
        cache = getattr(dest,field)
        for key,value in getattr(source,field).items():
            if key not in cache:
                cache[key] = value
                dest.draft_keys.add((field,key))
                added += 1
                if len(cache)>512:
                    dest.draft_keys.discard((field,cache.popitem(last=False)[0]))
    return added


def moving_tray(reference, current, settings, tiles, previous):
    # A new, stationary held face can appear all at once. Require a departure
    # as well as an arrival in the same region before using the fast path.
    from .autoplay import transient_tray
    if previous is None or previous.shape != current.shape or current.shape != reference.shape:
        return False
    minimum = .035*settings.tile_width*settings.tile_height
    movement = False
    for area in region_slices(settings.stock_regions,*current.shape[:2][::-1]):
        if not current[area].size:
            return False
        def added(image):
            return cv2.subtract(cv2.inRange(image[area],(145,)*3,(255,)*3),baseline)
        baseline = cv2.inRange(reference[area],(145,)*3,(255,)*3)
        old,new = added(previous),added(current)
        if cv2.countNonZero(new) <= minimum:
            continue
        if (cv2.countNonZero(cv2.subtract(old,new)) < minimum or
                cv2.countNonZero(cv2.subtract(new,old)) < minimum):
            return False
        movement = True
    return movement and transient_tray(reference,current,settings,tiles,previous)


def clear_slots(reference,current,settings,tiles):
    """Reject even a small new bright face, but allow saturated score effects."""
    if reference.shape != current.shape or not settings.stock_regions:
        return False
    for tile in tiles:
        if tile.visual.get('stock'):
            a,b = face(reference,tile),face(current,tile)
            if not a.size or cv2.norm(a,b,cv2.NORM_INF)>10:
                return False
    effect = False
    for area in region_slices(settings.stock_regions,*current.shape[:2][::-1]):
        old,new = reference[area],current[area]
        if not old.size:
            return False
        changed = cv2.bitwise_not(cv2.inRange(cv2.absdiff(old,new),(0,)*3,(12,)*3))
        pixels = cv2.countNonZero(changed)
        if not pixels:
            continue
        if pixels > .18*settings.tile_width*settings.tile_height:
            return False
        # Require both the previous and the current pixel to be distinctly
        # non-paper. A light face, white glint or dim grey edge blocks the shortcut.
        for crop in (old,new):
            light = cv2.inRange(crop,(105,)*3,(255,)*3)
            if cv2.countNonZero(cv2.bitwise_and(changed,light)):
                return False
        effect = True
    return effect


class DraftThrottle:
    """After repeated misses skip distinct board generations, then probe again."""
    def __init__(self):
        self.misses = self.remaining = 0
        self.skipped = None

    def feedback(self,accepted):
        if accepted:
            self.misses = self.remaining = 0
        else:
            self.misses += 1
            if self.misses >= 3:
                self.remaining = min(6,2*(self.misses-2))

    def suppress(self,token):
        if token == self.skipped:
            return True
        if not self.remaining:
            return False
        self.remaining -= 1
        self.skipped = token
        return True
