"""Optional pair verification. No click is issued by this module."""
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
from uuid import uuid4

import cv2

from .core import prioritize_pairs, same_face_detail, write_image


def identity(tile, size):
    x,y,w,h = tile.rect
    return (tile.pattern, round((x+w/2)*6/size[0]), round((y+h/2)*6/size[1]))


def pair_key(faces, size):
    return frozenset(identity(t,size) for t in faces)


def face(image, tile):
    x,y,w,h = map(round, tile.rect)
    return image[y:y+h,x:x+w]


@dataclass
class Attempt:
    image: object
    result: object
    faces: tuple
    started: float
    key: frozenset


class Attempts:
    def __init__(self):
        self.pending = None
        self.counts = Counter()
        self.layout = None

    def begin(self, image, result, selected, now, settings):
        tiles = {t.index:t for t in result.tiles}
        faces = tuple(tiles[i] for i in selected)
        size = (settings.tile_width, settings.tile_height)
        self.pending = Attempt(image, result, faces, now, pair_key(faces,size))

    def resolve(self, image, result, settings):
        size = (settings.tile_width, settings.tile_height)
        layout = frozenset(identity(t,size) for t in result.tiles)
        if self.layout != layout:
            self.counts.clear()
        self.layout = layout
        attempt, self.pending = self.pending, None
        failed = None
        if (attempt and attempt.image.shape == image.shape and len(attempt.key)==2
                and attempt.key <= layout and all(same_face_detail(face(attempt.image,t),face(image,t))
                                                 for t in attempt.faces)):
            failed = attempt
            self.counts[attempt.key] += 1
        if settings.exclude_failure and self.counts:
            tiles = {t.index:t for t in result.tiles}
            candidates = getattr(result, 'candidate_pairs', result.pairs)
            result.candidate_pairs = [p for p in candidates if
                self.counts[pair_key([tiles[i] for i in p],size)] < settings.failure_limit]
            prioritize_pairs(result, settings)
        return failed


def save_attempt(root, attempt, after, settings, elapsed):
    folder = root/'failures'/(datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'-'+uuid4().hex[:6])
    folder.mkdir(parents=True)
    marked = attempt.image.copy()
    centers = []
    for tile in attempt.faces:
        x,y,w,h = map(round,tile.rect)
        centers.append([x+w//2,y+h//2])
        cv2.rectangle(marked,(x,y),(x+w,y+h),(0,0,255),2)
        cv2.putText(marked,'#'+str(tile.index),(x,y+18),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,255),2)
    write_image(folder/'before.png',attempt.image)
    write_image(folder/'after.png',after)
    write_image(folder/'annotated.png',marked)
    data = attempt.result.to_dict()
    data.update(reason='安定後も両方の牌が同じ位置・柄で残存', centers_in_board=centers,
                selected=[t.index for t in attempt.faces], click_interval=settings.pair_click_interval,
                wait_seconds=round(elapsed,3))
    (folder/'result.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
