"""Optional evidence for helper-issued pairs. Never used as ground truth."""
from collections import Counter
from contextlib import closing
from datetime import datetime
from hashlib import sha256
import json
import sqlite3
import time

import cv2

from . import __version__
from .attempts import face
from .core import same_face_detail
from .planner import matches, signature


def _held(tiles):
    return Counter(t.pattern for t in tiles if t.visual.get('stock'))


def _patch(image, rect):
    x,y,w,h = map(round,rect)
    crop = image[y:y+h,x:x+w]
    if crop.size:
        return cv2.resize(crop,(20,24),interpolation=cv2.INTER_AREA)


def snapshot(image, board, tiles, automatic):
    """Keep only the two faces and small reference samples during a burst."""
    if len(tiles)!=2 or not all(t.pattern for t in tiles):
        return None
    stock = _held(board.tiles)
    if None in stock:
        return None
    records = []
    for tile in tiles:
        held = bool(tile.visual.get('stock'))
        if held:
            stock[tile.pattern] -= 1
        crop = face(image,tile)
        if not crop.size:
            return None
        records.append((dict(index=tile.index,pattern=tile.pattern,rect=list(tile.rect),
                             stock=held,layer=tile.visual.get('estimated_layer'),
                             reason=tile.reason,auto_reason=tile.auto_reason,
                             confidence=float(tile.confidence),signature=signature(tile)),crop.copy()))
    if all(r['stock'] for r,_ in records):
        return None
    targets = {t.index for t in tiles}
    other = [t for t in board.tiles if t.index not in targets and not t.visual.get('stock') and t.pattern]
    anchors = [(tuple(t.rect),_patch(image,t.rect)) for t in other[::max(1,len(other)//24)][:32]]
    return time.monotonic(),image.shape,automatic,+stock,anchors,records


def verify(attempt,image,result,now):
    started,shape,automatic,stock,anchors,records = attempt
    if not 0 <= now-started <= 12 or image.shape!=shape or _held(result.tiles)!=stock:
        return None
    stable = 0
    for rect,old in anchors:
        new = _patch(image,rect)
        if old is not None and new is not None and cv2.absdiff(old,new).mean()<=6:
            stable += 1
    if stable < 2 or not any(not t.visual.get('stock') for t in result.tiles):
        return None
    crops = []
    for record,before in records:
        if any(matches(record['signature'],t) for t in result.tiles):
            return None
        x,y,w,h = map(round,record['rect'])
        after = image[y:y+h,x:x+w]
        if same_face_detail(before,after) or before.shape!=after.shape:
            return None
        # Require a material interior change, even if the detector missed a face.
        delta = cv2.absdiff(before,after)[h//6:h-h//6,w//6:w-w//6]
        if not delta.size or (delta.max(axis=2)>45).mean()<.055:
            return None
        crops.extend([before,after.copy()])
    meta = dict(version=__version__,recorded=datetime.now().isoformat(timespec='milliseconds'),
                source='0キー' if automatic else '数字キー',elapsed_ms=round((now-started)*1000),
                anchors=stable,faces=[r for r,_ in records],verified_by_user=False)
    return meta,crops


def save(root, samples, limit):
    folder = root/'success'
    folder.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(folder/'samples.sqlite3')) as db:
        page = db.execute('PRAGMA page_size').fetchone()[0]
        quota = int(limit*1024**2//page)
        if db.execute('PRAGMA page_count').fetchone()[0] > quota:
            return '取得成功記録の容量上限です'
        db.execute(f'PRAGMA max_page_count={quota}')
        db.execute('CREATE TABLE IF NOT EXISTS records (digest TEXT UNIQUE, info TEXT, a BLOB, b BLOB, c BLOB, d BLOB)')
        saved = 0
        for meta,crops in samples:
            blobs = []
            for crop in crops:
                ok,data = cv2.imencode('.png',crop)
                if not ok:
                    raise ValueError('取得画像を圧縮できません')
                blobs.append(data.tobytes())
            key = sha256(json.dumps([t['rect'] for t in meta['faces']]).encode()+blobs[0]+blobs[2]).hexdigest()
            try:
                with db:
                    added = db.execute('INSERT OR IGNORE INTO records VALUES(?,?,?,?,?,?)',
                                       (key,json.dumps(meta,ensure_ascii=False),*blobs))
                    saved += added.rowcount
            except sqlite3.OperationalError as e:
                if getattr(e,'sqlite_errorcode',None)==sqlite3.SQLITE_FULL:
                    return '取得成功記録の容量上限です'
                raise
        return f'取得成功候補を{saved}組保存'


def recent(root, rowid=None):
    path = root/'success'/'samples.sqlite3'
    if not path.exists():
        return [] if rowid is None else None
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        if rowid is None:
            return [(i,json.loads(s)) for i,s in db.execute(
                'SELECT rowid,info FROM records ORDER BY rowid DESC LIMIT 200')]
        return db.execute('SELECT a,b,c,d FROM records WHERE rowid=?',(rowid,)).fetchone()
