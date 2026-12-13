"""Bounded search on visible tiles only. Predictions never authorize clicks."""
from itertools import combinations
from time import perf_counter


def dependencies(tile, tiles):
    """Return removable blockers. Unknown or conflicting geometry stays locked."""
    v = tile.visual
    if tile.state == '取れる':
        return ()
    if not tile.pattern or v.get('gap_blocker') or v.get('history_blocker'):
        return None
    grid = v.get('half_grid')
    level = tile.level if tile.level is not None else v.get('estimated_layer')
    if level is None:
        # Few faces can prevent absolute grid fitting. Infer ONLY relative
        # neighbours for an uninterrupted, aligned row of full faces.
        if not v.get('complete_face') or v.get('overlaps') or v.get('higher_blocker') or tile.above:
            return None
        x,y,w,h = tile.rect
        sides = [set(),set()]
        for other in tiles:
            if other is tile or other.visual.get('stock'):
                continue
            a,b,c,d = other.rect
            if abs(b-y)>.96*h or abs(a-x)>1.12*w:
                continue
            if (other.level is not None or other.visual.get('estimated_layer') is not None
                    or not other.visual.get('complete_face') or other.visual.get('overlaps')
                    or abs(y-b)>.035*h or abs(h-d)>.06*h or abs(w-c)>.06*w
                    or abs((a-x-w) if a>x else (x-a-c))>.05*w):
                return None
            sides[int(a>x)].add(other.index)
        if all(len(s)==1 for s in sides):
            return set(), *sides
        return None
    left, right, above = set(), set(), set(tile.above)
    for other in tiles:
        if other is tile or other.visual.get('stock'):
            continue
        ov = other.visual
        z = other.level if other.level is not None else ov.get('estimated_layer')
        if z is None:
            continue
        if grid and ov.get('half_grid'):
            a,b = ov['half_grid']
            dx,dy = (a-grid[0])/2, (b-grid[1])/2
        elif tile.level is not None and other.level is not None:
            dx,dy = other.board_x-tile.board_x, other.board_y-tile.board_y
        else:
            x,y,w,h = tile.rect
            a,b,c,d = other.rect
            if abs(c-w)>.12*w or abs(d-h)>.12*h or z != level:
                continue
            dx,dy = (a-x)/w, (b-y)/h
        if abs(dy) >= .975:
            continue
        if z > level and abs(dx)<.975:
            above.add(other.index)
        if z == level and .88 <= abs(dx) <= 1.12:
            (left if dx<0 else right).add(other.index)
    if ((v.get('higher_blocker') and not above) or (v.get('left_blocked') and not left)
            or (v.get('right_blocked') and not right)):
        return None
    if not above and not (left and right):
        return None
    return above,left,right


MAX_STOCK_MOVES = 3


def stock_advice(tiles, capacity, rules, options, initial, full, bits, check, deeper=False):
    """Move exposed faces into storage; held faces stay matchable."""
    held = {t.index for t in tiles if t.visual.get('stock')}
    free_slots = capacity - len(held)
    if free_slots <= 0:
        return None
    candidates = [(t.index,bits[t.index]) for t in tiles if t.index not in held and t.pattern]
    best = suggestion = None

    limit = min(2,free_slots-1)
    def explore(indices, moved, previous_free):
        nonlocal best, suggestion
        for index,bit in candidates:
            check()
            if not bit & previous_free or moved & bit:
                continue
            # Two independent moves in reverse order lead to the same position.
            if indices and index < indices[0] and bit & initial:
                continue
            order = indices + [index]
            taken = moved | bit
            remaining = full ^ taken
            free = initial | taken
            for face,top,left,right in rules:
                if not remaining & top and not (remaining & left and remaining & right):
                    free |= face
            pairs = []
            for pair,both in options:
                check()
                if free & both == both:
                    pairs.append(pair)
            if not pairs:
                if len(order)<limit:
                    explore(order,taken,free)
                continue
            # Prefer recovering a stored face, then preserving empty slots.
            if free_slots <= len(order):
                continue
            if free_slots == len(order)+1:
                pairs = [p for p in pairs if any(i in held or i in order for i in p)]
                if not pairs:
                    continue
            pairs.sort(key=lambda p:sum(i in held or i in order for i in p),reverse=True)
            def next_moves(pair):
                # A moved tile no longer blocks its neighbours, but can still match.
                removed = bits[pair[0]] | bits[pair[1]]
                board = remaining & ~removed
                available = free & ~removed
                for face,top,left,right in rules:
                    if board & face and not board & top and not (board & left and board & right):
                        available |= face
                possible = []
                for p,both in options:
                    check()
                    if available & both == both:
                        possible.append(p)
                return possible
            follow = []
            if deeper:
                variants = [(p,next_moves(p)) for p in pairs]
                first,follow = max(variants,key=lambda v:(
                    bool(v[1]) or len(tiles)==2,sum(i in held or i in order for i in v[0]),len(v[1])))
                pairs[0] = first
            recovery = sum(i in held or i in order for i in pairs[0])
            unlocked = (free & ~initial).bit_count()
            score = (recovery-len(order),-len(order),len(pairs),unlocked)
            if deeper:
                score = (bool(follow), *score, len(follow))
            if best is None or score > best:
                best = score
                suggestion = dict(move=order, pair=pairs[0], candidates=len(pairs),
                                  next_pair=follow[0] if follow else None, next_count=len(follow),
                                  unlocked=unlocked, recovery=recovery, slots_left=free_slots-len(order))
    # Exhaust short routes first so deeper searches cannot starve them.
    if limit > 0:
        explore([],0,initial)
    if suggestion is None and free_slots > MAX_STOCK_MOVES:
        limit = MAX_STOCK_MOVES
        explore([],0,initial)
    return suggestion


def preview_path(route, steps, initial, rules, options, full, mask, check):
    # Extend only a displayed sequence, without altering ranking or reservations.
    path = list(route[:steps+1])
    remaining = full
    for pair in path:
        remaining ^= mask(pair)
    while remaining and len(path)<=steps:
        check()
        free = initial & remaining
        for bit,top,left,right in rules:
            if remaining & bit and not remaining & top and not (remaining & left and remaining & right):
                free |= bit
        for pair,both in options:
            check()
            if free & both == both:
                path.append(pair)
                remaining ^= both
                break
        else:
            break
    return path


def search(result, settings, cancelled=lambda: False):
    start = perf_counter()
    deadline = start + settings.search_ms / 1000
    tiles = result.tiles
    count = len(tiles)
    endgame = settings.endgame and count <= settings.endgame_tiles
    depth = count//2 if endgame else settings.search_depth
    roots = list(getattr(result,'candidate_pairs',result.pairs))
    routes = {}
    stats = dict(nodes=1, depth=0, endgame=endgame, timed_out=False,
                 warnings=[], choices=[], strategy=[], traps=[], stock_advice=None, previews=[], preview_timeout=False)
    memo = {}
    def check():
        if cancelled() or perf_counter() >= deadline:
            raise TimeoutError
    bits = {t.index:1<<i for i,t in enumerate(tiles)}
    full = (1<<count)-1
    locked = set()
    def mask(indices):
        return sum(bits.get(i,1<<count) for i in indices)

    # Reuse the legal moves for the same subset across different removal orders.
    positions = {}
    def position(remaining):
        if remaining not in positions:
            check()
            free = remaining & initial
            for bit,top,left,right in rules:
                if remaining & bit and not remaining & top and not (remaining & left and remaining & right):
                    free |= bit
            positions[remaining] = (free, [(p,b) for p,b in options if free & b == b])
        return positions[remaining]

    def continuation(remaining):
        if not remaining:
            return (2,0)
        moves = position(remaining)[1]
        return (int(bool(moves)),len(moves))

    def solve(remaining, budget):
        check()
        if not remaining or not budget:
            return ()
        if remaining in memo:
            return memo[remaining]
        stats['nodes'] += 1
        best = ()
        best_score = ()
        for pair, pair_bits in position(remaining)[1]:
            check()
            stats['depth'] = max(stats['depth'], depth-budget+1)
            path = (pair,) + solve(remaining ^ pair_bits, budget-1)
            rank = score(path)
            if settings.deeper_strategy:
                left = remaining
                for move in path:
                    left ^= mask(move)
                rank = (len(path),*continuation(left),rank[1])
            if rank > best_score:
                best_score = rank
                best = path
                if len(best)*2 == remaining.bit_count():
                    break
        memo[remaining] = best
        return best

    def score(path):
        return len(path), sum(any(i in locked for i in pair) for pair in path)
    try:
        initial = 0
        rules = []
        groups = {}
        catalog = getattr(result,'match_groups',{})
        for tile in tiles:
            check()
            if not tile.pattern:
                continue
            bit = bits[tile.index]
            dep = dependencies(tile,tiles)
            if dep is None:
                continue
            if dep:
                locked.add(tile.index)
                rules.append((bit,*map(mask,dep)))
            else:
                initial |= bit
            group = catalog.get(tile.pattern,tile.visual.get('match_group',tile.pattern))
            groups.setdefault(group,[]).append(tile.index)
        options = []
        for members in groups.values():
            for pair in combinations(members,2):
                check()
                if any(i in locked for i in pair):
                    options.append((pair,mask(pair)))
        # Retain only confirmed pairs among currently free tiles, including stock.
        options.extend((tuple(p),mask(p)) for p in roots)
        for p in roots:
            check()
            pair = tuple(p)
            stats['depth'] = max(stats['depth'],1)
            path = (pair,) + solve(full ^ mask(pair),depth-1)
            routes[pair] = path
        if (not roots and settings.suggest_stock and settings.stock_regions
                and not getattr(result,'stock_wait',False)):
            stats['stock_advice'] = stock_advice(tiles, settings.stock_capacity, rules, options,
                                                  initial, full, bits, check, settings.deeper_strategy)
        if settings.deeper_strategy:
            # For each legal first move compare all legal replies, including
            # alternative splits of a quartet. Never create a playable pair.
            groups4 = [set(ids) for ids in groups.values() if len(ids)==4]
            for pair in routes:
                check()
                remaining = full ^ mask(pair)
                free, moves = position(remaining)
                siblings = next((g.difference(pair) for g in groups4 if g.issuperset(pair)),None)
                split = False
                viable = 0
                best_reply = (0,0)
                for reply,both in moves:
                    check()
                    future = continuation(remaining ^ both)
                    if future[0]:
                        viable += 1
                        if siblings and siblings == set(reply):
                            split = True
                    best_reply = max(best_reply,future)
                opened = (free & ~initial).bit_count()
                if remaining and moves and not viable:
                    stats['traps'].append(pair)
                stats['strategy'].append((pair,(int(not remaining or bool(viable)),viable,
                                               opened,int(split),best_reply[1])))
        if count>2 and (settings.deeper_strategy or settings.warn_dead_end or (settings.pair_ranks or {}).get('safe')):
            for pair in routes:
                check()
                remaining = full ^ mask(pair)
                moves = position(remaining)[1]
                if settings.deeper_strategy:
                    stats['choices'].append((pair,len(moves)))
                if not moves:
                    stats['warnings'].append(pair)
        if settings.show_chain:
            try:
                for path in routes.values():
                    stats['previews'].append(preview_path(path,settings.preview_steps,initial,rules,
                                                          options,full,mask,check))
            except TimeoutError:
                stats['preview_timeout'] = True
    except TimeoutError:
        stats['timed_out'] = True
        stats['warnings'] = []
        stats['strategy'] = []
        stats['traps'] = []
    stats['elapsed_ms'] = round((perf_counter()-start)*1000,3)
    stats['clear'] = any(len(path)*2==count for path in routes.values())
    scores = {p:(int(len(path)*2==count), *score(path)) for p,path in routes.items()}
    return routes,scores,stats


def apply_plan(result, settings, plan):
    from .core import prioritize_pairs
    routes,scores,stats = plan
    result.routes = routes
    result.route_scores = scores
    result.next_choices = {} if stats['timed_out'] else dict(stats['choices'])
    result.strategy = dict(stats.get('strategy',[]))
    result.danger_pairs = set(stats['warnings']) | set(stats.get('traps',[]))
    result.advice = stats['stock_advice']
    result.preview_paths = {tuple(path[0]):path for path in stats['previews']}
    result.hint_style = (settings.chain_opacity/100,settings.dash_speed if settings.animate_chain else 0,
                         settings.chain_numbers,settings.warn_dead_end,settings.preview_steps)
    if scores and not stats['timed_out']:
        prioritize_pairs(result,settings)
    path = routes.get(tuple(result.pairs[0]),()) if result.pairs else ()
    result.plan_info = dict(stats, route=list(path), reserved=max(0,len(path)-1) if settings.reserve_chain else 0)
    result.dashed_route = settings.show_chain


def signature(tile):
    x,y,w,h = tile.rect
    return tile.pattern,x+w/2,y+h/2,w,h


def matches(sig, tile):
    name,x,y,w,h = sig
    other,a,b,c,d = signature(tile)
    return name==other and abs(a-x)<.18*w and abs(b-y)<.18*h and abs(w-c)<.2*w and abs(h-d)<.2*h


def reserve(result, selected):
    route = getattr(result,'routes',{}).get(tuple(selected),())
    if len(route)<2:
        return None
    lookup = {t.index:signature(t) for t in result.tiles}
    return tuple(tuple(lookup[i] for i in pair) for pair in route)


def check_reservation(reservation, result):
    if not reservation or len(reservation)<2:
        return None, '予約なし'
    if any(matches(sig,t) for sig in reservation[0] for t in result.tiles):
        return None, '直前の牌が残存'
    pair = []
    for sig in reservation[1]:
        found = [t for t in result.tiles if matches(sig,t)]
        if len(found)!=1:
            return None, '予約した柄・位置が未検出または重複'
        tile = found[0]
        if tile.state != '取れる':
            return None, f'#{tile.index} {tile.state}（{tile.reason}）'
        pair.append(tile.index)
    for p in getattr(result,'candidate_pairs',result.pairs):
        if set(p)==set(pair):
            return p, None
    return None, '再認識後のペア候補外'


def confirm(reservation, result):
    return check_reservation(reservation, result)[0]
