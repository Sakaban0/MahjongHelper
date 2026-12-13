"""Offline analysis of labelled boards and opt-in collection of unverified cases."""
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4
import json
import cv2
import numpy as np

PARAMS = ('threshold','ambiguity_margin','surface_brightness')
LABELS = ('柄しきい値','候補差','明るさ下限')


def classify(saved):
    boxes = [t['rect'] for t in saved if t.get('user_expected') != '検出がおかしい']
    info = {}
    for t in saved:
        x,y,w,h = t['rect']
        row = [a for a,b,c,d in boxes if min(y+h,b+d)-max(y,b) >= min(h,d)*.5]
        left = any(a < x-w*.45 for a in row)
        right = any(a > x+w*.45 for a in row)
        pos = ('中央' if left and right else '左端' if right else '右端' if left else '単独')
        vis = t.get('visual') or {}
        if vis.get('stock'):
            pos = '保有マス'
        overlap = max((max(0,min(x+w,a+c)-max(x,a))*max(0,min(y+h,b+d)-max(y,b))
                       /max(1,w*h) for a,b,c,d in boxes if (x,y,w,h)!=(a,b,c,d)),default=0)
        depth = t.get('user_expected_layer')
        level = vis.get('estimated_layer')
        if level is None:
            level = t.get('level')
        layer = f'{depth}段' if depth else f'{level+1}段（推定）' if isinstance(level,int) else '不明'
        name = t.get('user_expected_pattern') or t.get('pattern') or '不明'
        if name.startswith('自動-'):
            name = '自動柄（未分類）'
        info[t['index']] = {'横位置':pos,'段数':layer,'柄':name,
            '枠の重なり':'30%以上' if overlap>=.3 else '5〜30%未満' if overlap>=.05 else '5%未満'}
    return info


def weaknesses(report):
    groups = defaultdict(list)
    for b in report.get('boards',[]):
        for r in b['rows']:
            for axis,label in r.get('context',{}).items():
                groups[axis,label].append(r)
    result = []
    for (axis,label),rows in groups.items():
        wrong = sum(not r['correct'] for r in rows)
        false = sum(r['expected']=='取れない' and r['actual']=='取れる' for r in rows)
        missed = sum(r['expected']=='取れる' and r['actual']!='取れる' for r in rows)
        result.append((axis,label,len(rows),wrong,false,missed))
    return sorted(result,key=lambda v:(-v[3]/v[2],-v[3],-v[2],v[0],v[1]))


def reasons(previous, result, failure):
    flags = []
    if failure:
        flags.append('取得失敗の疑い')
    prior = {tuple(t.rect):t for t in previous.tiles} if previous else {}
    # Removing tiles normally changes the exposed layer and its neighbours.
    # Compare predictions only when the board geometry is unchanged.
    if set(prior) != {tuple(t.rect) for t in result.tiles}:
        prior = {}
    for tile in result.tiles:
        if tile.state=='判定不明':
            flags.append('可否不明')
        if not tile.pattern and tile.state=='取れる':
            flags.append('取得可・柄不明')
        old = prior.get(tuple(tile.rect))
        if old and old.pattern and tile.pattern and old.pattern != tile.pattern:
            flags.append('同位置の柄変化')
        elif old and old.pattern == tile.pattern and old.state != tile.state:
            flags.append('同位置の可否変化')
    return list(dict.fromkeys(flags))


def collect(root, image, data, limit):
    folder = Path(root)/'review'
    folder.mkdir(exist_ok=True,parents=True)
    thumb = cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(48,32),interpolation=cv2.INTER_AREA)
    used = 0
    for item in folder.glob('case-*'):
        used += sum(p.stat().st_size for p in item.iterdir() if p.is_file())
        if (item/'thumb.bin').exists():
            other = np.frombuffer((item/'thumb.bin').read_bytes(),dtype=np.uint8)
            if other.size==thumb.size and np.mean(cv2.absdiff(thumb,other.reshape(thumb.shape)))<.65:
                return '類似盤面を除外'
    ok,encoded = cv2.imencode('.png',image)
    if not ok:
        raise ValueError('盤面の圧縮に失敗しました')
    meta = json.dumps(data,ensure_ascii=False).encode('utf8')
    if used+encoded.nbytes+len(meta)+thumb.size > limit*1024**2:
        return '自動収集の容量上限です。一般設定で上限を変更できます。'
    target = folder/('case-'+datetime.now().strftime('%Y%m%d-%H%M%S-')+uuid4().hex[:8])
    target.mkdir()
    encoded.tofile(str(target/'board.png'))
    (target/'thumb.bin').write_bytes(thumb.tobytes())
    (target/'candidate.json').write_bytes(meta)
    return '未確認の盤面を収集しました'


def variants(settings):
    base = {k:getattr(settings,k) for k in PARAMS}
    yield base
    for key,step in zip(PARAMS,(.035,.02,15)):
        for sign in (-1,1):
            value = round(base[key]+step*sign,3)
            if 0<=value<=(255 if key==PARAMS[-1] else 1):
                yield dict(base,**{key:value})


def metrics(report):
    rows = [r for b in report['boards'] for r in b['rows']]
    return dict(total=len(rows),strict=sum(r['correct'] for r in rows),
                practical=sum(r['practical_correct'] for r in rows),
                unsafe=sum(r['expected']=='取れない' and r['actual']=='取れる' for r in rows),
                ms=round(sum(b['elapsed_ms'] for b in report['boards'])/max(1,len(report['boards'])),1))


def tune(root,base,settings,progress,cancelled):
    from .scoring import replay
    configs = list(variants(settings))
    results = []
    baseline = None
    for i,params in enumerate(configs,1):
        report = replay(root,base,settings,lambda msg: progress(f'探索 {i}/{len(configs)}　{msg}'),
                        cancelled,override=params,benchmark=baseline)
        if report is None or cancelled():
            return None
        if report['errors']:
            raise ValueError('探索を中断しました。読み込みエラー　'+report['errors'][0])
        if not report['boards']:
            raise ValueError('正解指定のある画像がありません。')
        if baseline is None:
            baseline = report
        m = metrics(report)
        rows = [r for b in report['boards'] for r in b['rows']]
        if i>1 and (m['total']!=results[0]['total'] or any('previous' not in r for r in rows)):
            raise ValueError('対象画像または正解が変化したため再実行してください。')
        danger = any(r['expected']=='取れない' and r['actual']=='取れる'
                     and r.get('previous')!='取れる' for r in rows)
        results.append(dict(m,params=params,danger=danger,report=report))
    first = results[0]
    eligible = [i for i,x in enumerate(results) if not x['danger'] and
                x['practical']>=first['practical'] and x['strict']>=first['strict'] and
                (x['practical']>first['practical'] or x['strict']>first['strict'] or x['unsafe']<first['unsafe'])]
    best = min(eligible,key=lambda i:(results[i]['unsafe'],-results[i]['practical'],
                                       -results[i]['strict'],results[i]['ms']),default=0)
    return dict(trials=results,best=best)
