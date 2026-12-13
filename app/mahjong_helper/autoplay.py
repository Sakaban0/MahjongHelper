"""Guards for optional 0-key actions. This module never sends input."""
from collections import Counter, deque
import copy
import cv2
from .attempts import face, pair_key
from .core import prioritize_pairs, same_face_detail, region_slices
from .planner import matches, signature, MAX_STOCK_MOVES


def held(board):
    return Counter(t.pattern for t in board.tiles if t.visual.get("stock"))


def inside_tray(tile, settings, shape):
    h,w = shape[:2]
    x,y,a,b = tile.rect
    return any(xs.start <= x+a//2 < xs.stop and ys.start <= y+b//2 < ys.stop
               for ys,xs in region_slices(settings.stock_regions,w,h))


def click_targets(board, selected, settings, shape):
    from .core import stock_pairs
    if not settings.stock_regions:
        return selected
    pairs = getattr(board,'candidate_pairs',board.pairs)
    if (getattr(board,'stock_wait',False) or
            selected not in stock_pairs(board.tiles,pairs,settings.stock_capacity)):
        return ()
    targets = []
    for tile in board.tiles:
        if tile.index not in selected or tile.visual.get('stock'):
            continue
        if inside_tray(tile,settings,shape):
            return ()
        targets.append(tile.index)
    return tuple(i for i in selected if i in targets)


RETRY_TRAY = object()
RETRY_FACE = object()


def transient_tray(before, after, settings, tiles, previous=None):
    """Allow particles or moving faces only with room for another board pair."""
    if before.shape != after.shape or not settings.stock_regions:
        return False
    held_tiles = [t for t in tiles if t.visual.get('stock')]
    spare = settings.stock_capacity - len(held_tiles) - 2
    if spare < 0 or any(not same_face_detail(face(before,t),face(after,t)) for t in held_tiles):
        return False
    if previous is not None and previous.shape != before.shape:
        return False
    size = max(1,settings.tile_width * settings.tile_height)
    def paper(image):
        return cv2.inRange(image,(145,)*3,(255,)*3)
    moving = 0.0
    streaks = 0
    for area in region_slices(settings.stock_regions,*before.shape[:2][::-1]):
        if not before[area].size:
            return False
        old,new = paper(before[area]),paper(after[area])
        if cv2.countNonZero(cv2.subtract(old,new)) > size*.04:
            return False
        added = cv2.subtract(new,old)
        # Isolated sparks on the felt are too small to occupy a slot.
        mask = cv2.morphologyEx(added,cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_RECT,(5,5)))
        count,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
        for i in range(1,count):
            pixels = int(stats[i,cv2.CC_STAT_AREA])
            # Floating score digits break into many narrow components.
            if pixels < size*.035 or (pixels < size*.12 and
                    stats[i,cv2.CC_STAT_WIDTH] < settings.tile_width*.55):
                continue
            # Narrow, moving glints can briefly bridge several slots. Never
            # exempt a stationary patch, a tile-sized body or missing paper.
            if previous is None:
                return False
            width,height = stats[i,cv2.CC_STAT_WIDTH:cv2.CC_STAT_HEIGHT+1]
            if (pixels + streaks < size*.16 and
                    (width < settings.tile_width*.12 or height < settings.tile_height*.10)):
                fragment = cv2.compare(labels,i,cv2.CMP_EQ)
                if cv2.countNonZero(cv2.bitwise_and(fragment,paper(previous[area]))) < .08*pixels:
                    streaks += pixels
                    continue
            patch = cv2.compare(labels,i,cv2.CMP_EQ)
            fresh = cv2.subtract(patch,paper(previous[area]))
            if cv2.countNonZero(fresh) < pixels*.22:
                # Faces can slide across one another without exposing the felt.
                # Require actual motion of the artwork, not just a brightness shift.
                if cv2.countNonZero(fresh) < pixels*.035:
                    return False
                delta = cv2.absdiff(after[area],previous[area])
                change = cv2.cvtColor(delta,cv2.COLOR_BGR2GRAY)
                if cv2.countNonZero(cv2.bitwise_and(patch,cv2.compare(change,60,cv2.CMP_GT))) < pixels*.13:
                    return False
            # The game enlarges flying faces to the width of a stock slot.
            pitch = new.shape[1]/max(1,settings.stock_capacity)
            unit = max(size,min(1.75*size,pitch*pitch))
            # Several disconnected pieces can belong to a single animated tile.
            moving += pixels/unit
            if moving > spare:
                return False
    return True


def stock_reason(expected,actual):
    if not all(actual):
        return '柄未確定'
    if any(n>1 for n in actual.values()):
        return '同一グループ重複'
    if actual.total()>expected.total():
        return '実測枚数が多い'
    if actual.total()<expected.total():
        return '実測枚数が少ない'
    return '柄グループ相違'


def tracked_tray(before,after,settings,board,selected):
    """Verify small translations for board-only moves without moving click coordinates."""
    from .projection import group
    held_tiles = [t for t in board.tiles if t.visual.get('stock')]
    if not held_tiles or len(held_tiles)+2>settings.stock_capacity or before.shape!=after.shape:
        return False
    names = {group(board,t) for t in held_tiles}
    targets = [t for t in board.tiles if t.index in selected and not t.visual.get('stock')]
    groups = {group(board,t) for t in targets}
    if (len(names)!=len(held_tiles) or not all(names) or len(targets)!=2
            or len(groups)!=1 or not all(groups) or names & groups):
        return False
    height,width = before.shape[:2]
    regions = list(region_slices(settings.stock_regions,width,height))
    old,new = [],[]
    for t in held_tiles:
        x,y,w,h = map(round,t.rect)
        d = max(1,round(min(w,h)*(.12 if len(held_tiles)==1 else .06)))
        region = next(((ys,xs) for ys,xs in regions if xs.start<=x and ys.start<=y
                       and x+w<=xs.stop and y+h<=ys.stop),None)
        if min(w,h)<10 or not region:
            return False
        ys,xs = region
        left,top = max(xs.start,x-d),max(ys.start,y-d)
        sample = face(before,t)
        if cv2.countNonZero(cv2.inRange(sample,(145,)*3,(255,)*3))<.35*w*h:
            return False
        search = after[top:min(ys.stop,y+h+d),left:min(xs.stop,x+w+d)]
        error,_,(dx,dy),_ = cv2.minMaxLoc(cv2.matchTemplate(search,sample,cv2.TM_SQDIFF_NORMED))
        if error>.012 or not same_face_detail(sample,search[dy:dy+h,dx:dx+w]):
            return False
        a,b = left+dx,top+dy
        if any(a<r and l<a+w and b<v and u<b+h for l,u,r,v in new):
            return False
        old.append((x,y,x+w,y+h))
        new.append((a,b,a+w,b+h))
    for ys,xs in regions:
        masks = []
        for img,rects in ((before,old),(after,new)):
            paper = cv2.inRange(img[ys,xs],(145,)*3,(255,)*3)
            for x,y,r,v in rects:
                cv2.rectangle(paper,(x-xs.start,y-ys.start),(r-xs.start-1,v-ys.start-1),0,-1)
            masks.append(paper)
        diff = cv2.absdiff(*masks)
        if cv2.countNonZero(diff)>.02*w*h or cv2.countNonZero(cv2.erode(diff,None,iterations=2)):
            return False
    return bool(regions)


def same_tray(before, after, settings, tiles):
    """Ignore effects on felt, while requiring the same faces and slot occupancy."""
    if stock_unchanged(before,after,settings):
        return True
    if before.shape != after.shape:
        return False
    h,w = after.shape[:2]
    for t in tiles:
        if t.visual.get('stock') and not same_face_detail(face(before,t),face(after,t)):
            return False
    for area in region_slices(settings.stock_regions,w,h):
        old,new = before[area],after[area]
        if not new.size:
            return False
        # A bright disappearing / arriving face changes a contiguous patch.
        # Shadows and particles on the dark tray don't count as tile paper.
        white = (255,255,255)
        paper = (145,145,145)
        delta = cv2.absdiff(cv2.inRange(old,paper,white),cv2.inRange(new,paper,white))
        if cv2.countNonZero(delta)>max(4,.02*settings.tile_width*settings.tile_height):
            return False
        if cv2.countNonZero(cv2.erode(delta,None,iterations=2)):
            return False
    return True


def remaining_stock(before, after, settings, board, taken, partner):
    """Locate surviving held faces after a mixed match, including shifted slots."""
    if (before.shape!=after.shape or same_face_detail(face(before,taken),face(after,taken))):
        return None
    h,w = after.shape[:2]
    slices = list(region_slices(settings.stock_regions,w,h))
    crops = [after[area].copy() for area in slices]
    if not crops or any(not crop.size for crop in crops):
        return None
    remaining = {}
    for t in board.tiles:
        if not t.visual.get('stock') or t.index==partner.index:
            continue
        sample = face(before,t)
        th,tw = sample.shape[:2]
        best = None
        for n,crop in enumerate(crops):
            if crop.shape[0]<th or crop.shape[1]<tw:
                continue
            error,_,(x,y),_ = cv2.minMaxLoc(cv2.matchTemplate(crop,sample,cv2.TM_SQDIFF_NORMED))
            if best is None or error<best[0]:
                best = error,n,x,y
        if best is None or best[0]>.025:
            return None
        _,n,x,y = best
        patch = crops[n][y:y+th,x:x+tw]
        if not same_face_detail(sample,patch):
            return None
        ys,xs = slices[n]
        remaining[t.index] = (x+xs.start,y+ys.start,tw,th)
        patch[:] = 0
    for crop in crops:
        bright = cv2.inRange(crop,(135,135,135),(255,255,255))
        if cv2.countNonZero(bright)>.18*settings.tile_width*settings.tile_height:
            return None
    return remaining


def refresh_queue(entries, before, after, settings, partner, positions):
    """Refresh only the tray coordinates. Keep original evidence for board tiles."""
    updated = []
    reference_image = before.copy()
    h,w = after.shape[:2]
    for area in region_slices(settings.stock_regions,w,h):
        reference_image[area] = after[area]
    for _,reference,snapshot,slots,pair in entries:
        if reference is not before:
            continue
        board = copy.copy(snapshot)
        board.tiles = [copy.copy(t) for t in snapshot.tiles if t.index!=partner.index]
        lookup = {t.index:t for t in board.tiles}
        if any(i not in lookup for i in pair):
            continue
        for t in board.tiles:
            if t.index in positions:
                t.rect = positions[t.index]
        board.candidate_pairs = [p for p in getattr(snapshot,'candidate_pairs',snapshot.pairs)
                                 if partner.index not in p]
        board.pairs = [p for p in snapshot.pairs if partner.index not in p]
        board.routes = {}
        updated.append((tuple(lookup[i] for i in pair),reference_image,board,slots,pair))
    return updated


def stock_unchanged(before, after, settings):
    if before.shape != after.shape:
        return False
    h,w = before.shape[:2]
    for area in region_slices(settings.stock_regions,w,h):
        crop = before[area]
        if not crop.size:
            return False
        delta = cv2.absdiff(crop,after[area])
        # A few dim animation pixels in an empty slot are not a new tile.
        # Bound by both the slot region and the expected face area.
        pixels = delta.shape[0]*delta.shape[1]
        limit = .01*min(pixels,settings.tile_width*settings.tile_height)
        changed = pixels-cv2.countNonZero(cv2.inRange(delta,(0,0,0),(12,12,12)))
        if changed>limit or (changed and cv2.norm(delta,cv2.NORM_INF)>40):
            return False
    return True


def stock_target(board, settings, moved=0):
    if not (settings.auto_stock and settings.lookahead and settings.suggest_stock
            and settings.stock_regions and board and not board.pairs and not getattr(board,"stock_wait",False)
            and not getattr(board,"candidate_pairs",()) and getattr(board,"advice",None)
            and not getattr(board,"plan_info",{}).get("timed_out",True)):
        return None
    ids = board.advice["move"]
    stock = held(board)
    if (not ids or None in stock or moved > sum(stock.values())
            or len(ids)+sum(stock.values()) >= settings.stock_capacity
            or moved+len(ids) > MAX_STOCK_MOVES):
        return None
    if (len(ids)+sum(stock.values())==settings.stock_capacity-1 and
            not board.advice.get("recovery")):
        return None
    return next((t for t in board.tiles if t.index==ids[0] and t.pattern
                 and not t.visual.get("stock") and t.state=="取れる"),None)


def unchanged(before, after, tile, settings):
    if before.shape!=after.shape or not same_face_detail(face(before,tile),face(after,tile)):
        return False
    h,w = before.shape[:2]
    if not stock_unchanged(before,after,settings):
        return False
    delta = cv2.absdiff(before,after)
    for area in region_slices(settings.ignored_regions+settings.stock_regions,w,h):
        delta[area]=0
    return cv2.countNonZero(cv2.inRange(delta,(0,0,0),(12,12,12)))==w*h


class AutoPlay:
    def __init__(self):
        self.projection = None
        self.recent_pair = None
        self.tray_sample = None
        self.deferred_faces = set()
        self.quick_match = None
        self.ticket = None
        self.cleared = False
        self.halted = False
        self.moved = 0
        self.stock_rescans = 0
        self.pending = deque(maxlen=64)
        self.blocked = set()
        self.layout = None

    def sent_stock(self, board, tile, partner=None):
        before = held(board)
        group = getattr(board,'match_groups',{})
        name = group.get(tile.pattern,tile.visual.get('match_group',tile.pattern))
        matches_in_tray = {t.pattern for t in board.tiles if t.visual.get('stock') and
                           group.get(t.pattern,t.visual.get('match_group',t.pattern))==name}
        if partner is not None:
            matches_in_tray = {partner.pattern}
        self.ticket = (before,signature(tile),matches_in_tray,partner is not None)
        self.cleared = False
        self.moved += 1

    def verify_stock(self, board):
        self.quick_match = None
        before,old,partners,paired = self.ticket
        self.ticket = None
        current = held(board)
        gone = not any(matches(old,t) for t in board.tiles if not t.visual.get("stock"))
        self.cleared = gone and any(before[p] and current==before-Counter([p]) for p in partners)
        stored = not paired and gone and current==before+Counter([old[0]])
        self.halted = not (self.cleared or stored)
        if self.cleared:
            self.moved = 0
        return not self.halted

    def sent_pair(self, image, tiles):
        self.pending.append([(signature(t),face(image,t).copy()) for t in tiles])

    def recover(self, image, board, settings):
        # Follow both faces across renumbering. A single survivor is inconclusive.
        size = (settings.tile_width,settings.tile_height)
        layout = frozenset((t.pattern,tuple(t.rect)) for t in board.tiles)
        if self.layout!=layout:
            self.blocked.clear()
        self.layout = layout
        failed = 0
        for attempt in self.pending:
            found = []
            for sig,patch in attempt:
                hits = [t for t in board.tiles if matches(sig,t)]
                if len(hits)!=1 or not same_face_detail(patch,face(image,hits[0])):
                    break
                found.append(hits[0])
            if len(found)==2 and found[0] is not found[1]:
                self.blocked.add(pair_key(found,size))
                failed += 1
        self.pending.clear()
        if self.blocked:
            tiles = {t.index:t for t in board.tiles}
            board.candidate_pairs = [p for p in getattr(board,"candidate_pairs",board.pairs)
                if pair_key([tiles[i] for i in p],size) not in self.blocked]
            prioritize_pairs(board,settings)
        return failed
