"""Replay labelled quick-debug boards without changing the saved examples."""
from collections import Counter
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import time
from uuid import uuid4

from . import __version__, improve
from .core import Recognizer, read_image

FIELDS = ('tile_width', 'tile_height', 'layer_dx', 'layer_dy', 'threshold',
          'ambiguity_margin', 'surface_brightness', 'flat_board', 'auto_pairs',
          'use_bright_face_cue', 'ignored_regions', 'stock_regions')
METRICS = ('取れる', '取れない', '段数', '誤検出解消', '検出漏れ解消', '柄')


def recognition_settings(settings):
    return {name: getattr(settings, name) for name in FIELDS}


def match_tiles(saved, detected):
    # Match all original boxes, including unmarked neighbours, before grading.
    candidates = []
    for old in saved:
        x, y, w, h = old['rect']
        for tile in detected:
            a, b, c, d = tile.rect
            area = max(0, min(x+w, a+c)-max(x, a)) * max(0, min(y+h, b+d)-max(y, b))
            overlap = area / max(1, w*h + c*d - area)
            if overlap >= .55:
                candidates.append((not old.get('user_missing'), overlap, old['index'], tile.index))
    matches = {}
    used = set()
    lookup = {t.index: t for t in detected}
    for _, _, index, current in sorted(candidates, reverse=True):
        if index not in matches and current not in used:
            matches[index] = lookup[current]
            used.add(current)
    return matches


def grade(saved, detected):
    matches = match_tiles(saved, detected)
    rows = []
    for old in saved:
        index = old['index']
        tile = matches.get(index)
        expected = old.get('user_expected')
        layer = old.get('user_expected_layer')
        checks = []
        if expected == '検出がおかしい':
            checks.append(('誤検出解消', '未検出', '検出あり' if tile else '未検出'))
        else:
            if old.get('user_missing'):
                checks.append(('検出漏れ解消','検出あり','検出あり' if tile else '未検出'))
            if old.get('user_expected_pattern'):
                checks.append(('柄',old['user_expected_pattern'], (tile.pattern or '柄不明') if tile else '未検出'))
            if expected in ('取れる', '取れない'):
                checks.append((expected, expected, tile.state if tile else '未検出'))
            if layer is not None:
                value = '未検出'
                if tile:
                    level = tile.visual.get('estimated_layer')
                    if level is None:
                        level = tile.level
                    value = '判定不明' if level is None else f'{level+1}段'
                checks.append(('段数', f'{layer}段', value))
        for metric, answer, actual in checks:
            rows.append(dict(index=index, rect=old['rect'], metric=metric, expected=answer,
                             actual=actual, correct=answer == actual, detected_rect=tile.rect if tile else None,
                             detected_index=tile.index if tile else None))
    return rows


def compare(report, previous):
    def key(board, row):
        return (board['image'], board['hash'], tuple(row['rect']), row['metric'], row['expected'])
    prior = {key(b, r): r for b in previous.get('boards', []) for r in b['rows']}
    prior_times = {(b['image'], b['hash']): b.get('elapsed_ms') for b in previous.get('boards', [])}
    for board in report['boards']:
        before = prior_times.get((board['image'], board['hash']))
        if before is not None and 'elapsed_ms' in board:
            board['previous_ms'] = before
            board['delta_ms'] = round(board['elapsed_ms']-before, 1)
        for row in board['rows']:
            old = prior.get(key(board, row))
            if old:
                row['previous'] = old['actual']
                row['previous_rect'] = old.get('detected_rect')
                if old['correct'] != row['correct']:
                    row['change'] = '改善' if row['correct'] else '悪化'


def records(root):
    return sorted(p for p in root.rglob('result*.json')
                  if p.relative_to(root).as_posix() != '9/result1.json'
                  and 'failures' not in p.relative_to(root).parts and re.fullmatch(r'result[0-9]*\.json', p.name))


def practical(expected, actual):
    return expected == actual or (expected == '取れない' and actual == '判定不明')


def access_stats(rows):
    access = [r for r in rows if r['metric'] in ('取れる', '取れない')]
    stars = [r for r in access if r['expected'] == '取れる']
    blocked = [r for r in access if r['expected'] == '取れない']

    def rate(group, predicate):
        count = sum(predicate(r) for r in group)
        return dict(count=count, total=len(group), rate=count/len(group) if group else None)

    return {
        '実用精度': rate(access, lambda r: practical(r['expected'], r['actual'])),
        '厳密精度': rate(access, lambda r: r['correct']),
        '誤取得率': rate(blocked, lambda r: r['actual'] == '取れる'),
        '取り逃し率': rate(stars, lambda r: r['actual'] != '取れる'),
        '判定保留率': rate(access, lambda r: r['actual'] == '判定不明'),
    }


def enrich(report):
    # Keep correct/change as strict results for compatibility with existing files.
    rows = []
    for board in report['boards']:
        board['access_stats'] = access_stats(board['rows'])
        for row in board['rows']:
            rows.append(row)
            ok = practical(row['expected'], row['actual'])
            row['practical_correct'] = ok
            if 'previous' in row and practical(row['expected'], row['previous']) != ok:
                row['practical_change'] = '改善' if ok else '悪化'
    report['access_stats'] = access_stats(rows)
    return report


def latest(root):
    folder = root / 'scores'
    for path in sorted(folder.glob('score-*.json'), reverse=True):
        try:
            data = json.loads(path.read_text(encoding='utf8'))
            if isinstance(data, dict) and data.get('boards'):
                return enrich(data)
        except (OSError, ValueError):
            continue
    return {}


def replay(root, base, settings, progress=lambda message: None, cancelled=lambda: False,
           *, override=None, benchmark=None, current=False):
    previous = latest(root) if override is None else (benchmark or {})
    report = dict(version=__version__, settings=recognition_settings(settings),
                  previous=previous.get('created'), boards=[], skipped=[], errors=[])
    files = records(root)
    readers = {}
    for i, path in enumerate(files, 1):
        if cancelled():
            return None
        name = path.relative_to(root).as_posix()
        progress(f'{i} / {len(files)}　{name}')
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            tiles = data['tiles'] + data.get('user_missing_tiles',[]) if data else []
            if not any(t.get('user_expected') or t.get('user_expected_layer') or t.get('user_missing')
                       or t.get('user_expected_pattern') for t in tiles):
                report['skipped'].append(name)
                continue
            board = path.with_name('board' + path.stem[6:] + '.png')
            image = read_image(board)
            if image is None:
                raise ValueError('画像を読み込めません')
            overrides = data.get('recognition_settings', {})
            config = {k: v for k, v in overrides.items() if k in FIELDS}
            if override is not None:
                config.update(override)
            elif current:
                config.update({k:getattr(settings,k) for k in improve.PARAMS})
            key = json.dumps(config, sort_keys=True)
            if key not in readers:
                options = replace(settings, **config)
                options.validate()
                readers.clear()
                readers[key] = Recognizer(options, base)
            started = time.perf_counter()
            result = readers[key].analyze(image)
            elapsed = round((time.perf_counter()-started)*1000, 1)
            rows = grade(tiles, result.tiles)
            context = improve.classify(tiles)
            for row in rows:
                row['context'] = context[row['index']]
            prediction = None
            if override is None and settings.lookahead and (result.pairs or (settings.suggest_stock and options.stock_regions)):
                from .planner import search, apply_plan
                apply_plan(result, options, search(result, options, cancelled))
                prediction = result.plan_info
            if not rows:
                raise ValueError('正解指定を解釈できません')
            report['boards'].append(dict(image=board.relative_to(root).as_posix(),
                hash=sha256(board.read_bytes()).hexdigest(), elapsed_ms=elapsed,
                saved_settings=bool(overrides), rows=rows))
            if prediction is not None:
                report['boards'][-1]['lookahead'] = prediction
            if settings.speed_details:
                report['boards'][-1]['performance'] = result.performance
        except Exception as error:
            report['errors'].append(f'{name}　{error}')
    if cancelled():
        return None
    compare(report, previous)
    enrich(report)
    report['weaknesses'] = improve.weaknesses(report)
    report['current_params'] = current or override is not None
    if override is not None:
        report['settings'].update(override)
        return report
    if report['boards']:
        now = datetime.now()
        report['created'] = now.isoformat(timespec='seconds')
        folder = root / 'scores'
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f'score-{now:%Y%m%d-%H%M%S-%f}-{uuid4().hex[:6]}.json'
        temp = target.with_suffix('.tmp')
        try:
            temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    return report


def summary(report):
    boards = report['boards']
    rows = [r for b in boards for r in b['rows']]
    count = sum(len({r['index'] for r in b['rows']}) for b in boards)
    lines = [f"正解指定のみ　対象 {len(boards)}画像・{count}牌　指定なし {len(report['skipped'])}件　エラー {len(report['errors'])}件"]
    if boards:
        avg = sum(b['elapsed_ms'] for b in boards)/len(boards)
        lines.append(f"平均認識時間 {avg:.1f} ms　現在の設定を使用 {sum(not b['saved_settings'] for b in boards)}画像")
    plans = [b['lookahead'] for b in boards if b.get('lookahead')]
    if plans:
        lines.append(f"先読み（別計測）{len(plans)}画像　平均 {sum(p['elapsed_ms'] for p in plans)/len(plans):.2f} ms"
                     f"　全消し候補 {sum(p['clear'] for p in plans)}　時間上限 {sum(p['timed_out'] for p in plans)}")
    shared = [b for b in boards if 'previous_ms' in b]
    if shared:
        old = sum(b['previous_ms'] for b in shared) / len(shared)
        new = sum(b['elapsed_ms'] for b in shared) / len(shared)
        ratio = f'、{(new-old)/old:+.1%}' if old else ''
        lines.append(f'共通{len(shared)}画像の平均　前回 {old:.1f} → 今回 {new:.1f} ms（{new-old:+.1f} ms{ratio}）')
    stats = access_stats(rows)
    def display(name):
        item = stats[name]
        if not item['total']:
            return f'{name} ―'
        return f"{name} {item['count']}/{item['total']}（{item['rate']:.1%}）"
    if stats['実用精度']['total']:
        lines.append('　'.join(display(k) for k in ('実用精度', '厳密精度')))
        lines.append('　'.join(display(k) for k in ('誤取得率', '取り逃し率', '判定保留率')))
    scores = []
    for metric in METRICS:
        values = [practical(r['expected'], r['actual']) for r in rows if r['metric'] == metric]
        if values:
            scores.append(f'{metric} {sum(values)}/{len(values)}（{sum(values)/len(values):.1%}）')
    if scores:
        lines.append('実用内訳　' + '　'.join(scores))
    missed = [r for r in rows if r['metric']=='検出漏れ解消']
    if missed:
        lines.append(f"指定した検出漏れの残り {sum(not r['correct'] for r in missed)}枚（指定 {len(missed)}枚）")
    if report.get('previous'):
        changes = Counter(r.get('change') for r in rows)
        applied = Counter(r.get('practical_change') for r in rows)
        common = sum('previous' in r for r in rows)
        lines.append(f"前回 {report['previous']} と共通 {common}項目　実用 改善{applied['改善']}・悪化{applied['悪化']}　厳密 改善{changes['改善']}・悪化{changes['悪化']}")
    if report.get('created'):
        lines.insert(0, f"採点日時 {report['created']}　v{report['version']}")
    return '\n'.join(lines + report['errors'][:3])
