"""Reproducible automatic-pair demos from the two supplied test images."""
from pathlib import Path
import json

from mahjong_helper.core import Settings, Recognizer, read_image, write_image, infer_size


def make(directory='examples/demo-auto'):
    directory = Path(directory)
    directory.mkdir(exist_ok=True)
    fixtures = Path(__file__).resolve().parents[1]/'tests'/'fixtures'
    cases = [('south', 'user_synthetic_board.png', (91, 68, 46, 67)),
             ('five', 'pair_report_board.png', (698, 178, 75, 110))]
    for name, filename, (x, y, w, h) in cases:
        image = read_image(fixtures/filename)
        write_image(directory/f'{name}-board.png', image)
        write_image(directory/f'{name}-example.png', image[y:y+h, x:x+w])
        width, height = infer_size(image)
        settings = Settings(tile_width=width, tile_height=height,
            templates=[{'id':name, 'group':name, 'path':f'{name}-example.png'}])
        settings.save(directory/f'{name}-settings.json')
        result = Recognizer(settings, directory).analyze(image)
        (directory/f'{name}-result.json').write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'{name}: {len(result.tiles)} candidates, {len(result.pairs)} automatic pairs, {result.elapsed_ms:.2f} ms')


if __name__ == '__main__':
    make()
