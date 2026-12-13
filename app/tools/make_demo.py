"""Generate clearly labelled synthetic fixtures, never game assets."""
from pathlib import Path
import json
import random
import cv2
import numpy as np

from mahjong_helper.core import Settings, write_image


def face(pattern):
    image = np.full((80, 60, 3), 240, np.uint8)
    if pattern == 'circle':
        for y in (24, 55):
            cv2.circle(image, (30, y), 10, (35, 70, 190), 3)
    elif pattern == 'bars':
        for x in (18, 30, 42):
            cv2.line(image, (x, 19), (x, 60), (30, 110, 20), 4)
    else:
        cv2.line(image, (15, 22), (45, 57), (170, 40, 30), 5)
        cv2.line(image, (45, 22), (15, 57), (170, 40, 30), 5)
    return image


def make(directory='examples/demo'):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    examples = directory/'templates'
    examples.mkdir(exist_ok=True)
    settings = Settings(flat_board=True, tile_width=60, tile_height=80)
    for pattern in ('circle', 'bars', 'cross'):
        write_image(examples/f'{pattern}.png', face(pattern))
        settings.templates.append({'id': pattern, 'group': pattern, 'path': f'templates/{pattern}.png'})
    settings.save(directory/'settings.json')
    settings.flat_board = False
    settings.save(directory/'settings-layered.json')
    truth = []
    for seed in range(5):
        rng = random.Random(seed)
        board = np.full((460, 700, 3), (48, 82, 35), np.uint8)
        positions = rng.sample([(x, y) for x in range(40, 640, 80) for y in range(30, 350, 100)], 12)
        patterns = list(('circle', 'bars', 'cross') * 4)
        rng.shuffle(patterns)
        tiles = []
        for (x, y), pattern in zip(positions, patterns):
            board[y:y+80, x:x+60] = face(pattern)
            tiles.append({'rect': [x, y, 60, 80], 'pattern': pattern})
        # This text is deliberately outside the test board to avoid fake tile contours.
        cv2.putText(board, f'SYNTHETIC TEST {seed}', (20, 450), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        write_image(directory/f'board_{seed}.png', board)
        truth.append(tiles)
    (directory/'truth.json').write_text(json.dumps(truth, indent=2), encoding='utf-8')
    ambiguous = np.full((260, 360, 3), (48, 82, 35), np.uint8)
    ambiguous[90:170, 90:150] = face('circle')
    ambiguous[60:140, 115:175] = face('bars')
    ambiguous[90:170, 260:320] = face('circle')
    write_image(directory/'overlap_ambiguous.png', ambiguous)
    return directory


if __name__ == '__main__':
    make()
    print('examples/demo/: synthetic images only; not real game validation')
