"""User supplied synthetic board; contains pre-existing yellow annotations.

Only manually identified visible face regions are labelled. This is not ground
truth for hidden tiles, tile count, layers, or real-game recognition accuracy.
"""
from pathlib import Path
import tempfile
import unittest
import cv2

from mahjong_helper.core import Settings, Recognizer, infer_size, read_image, write_image

IMAGE = Path(__file__).parent/'fixtures'/'user_synthetic_board.png'
FACE_CENTRES = [(185, 66), (467, 92), (114, 101), (317, 120), (268, 120),
                (365, 120), (415, 121), (106, 195), (485, 225), (100, 260),
                (492, 302), (124, 328), (220, 363), (268, 363), (317, 363),
                (130, 406), (371, 405), (499, 413), (426, 448)]
SOUTH_CENTRES = [(114, 101), (467, 92), (485, 225), (220, 363)]


def contains(rect, point):
    x, y, w, h = rect
    return x <= point[0] < x+w and y <= point[1] < y+h


class AttachmentTests(unittest.TestCase):
    def setUp(self):
        self.image = read_image(IMAGE)
        width, height = infer_size(self.image)
        self.settings = Settings(tile_width=width, tile_height=height)

    def test_size_and_full_face_positions(self):
        self.assertTrue(44 <= self.settings.tile_width <= 51)
        self.assertTrue(62 <= self.settings.tile_height <= 73)
        result = Recognizer(self.settings, IMAGE.parent).analyze(self.image)
        for centre in FACE_CENTRES:
            self.assertEqual(sum(contains(t.rect, centre) for t in result.tiles), 1, centre)
        for tile in result.tiles:
            self.assertEqual(sum(contains(tile.rect, centre) for centre in FACE_CENTRES), 1, tile.rect)
        self.assertTrue(all(t.pattern is None for t in result.tiles))
        self.assertFalse(result.pairs)

    def test_one_south_example_recognizes_four_visible_souths(self):
        with tempfile.TemporaryDirectory() as directory:
            write_image(Path(directory)/'south.png', self.image[68:135, 91:137])
            self.settings.templates = [{'id':'south', 'group':'south', 'path':'south.png'}]
            result = Recognizer(self.settings, directory).analyze(self.image)
            recognized = [t for t in result.tiles if t.pattern == 'south']
            self.assertEqual(len(recognized), 4)
            for centre in SOUTH_CENTRES:
                self.assertEqual(sum(contains(t.rect, centre) for t in recognized), 1)
            expected = {t.index for t in recognized if any(contains(t.rect, p) for p in [(114, 101), (485, 225)])}
            self.assertEqual(len(result.pairs), 1)
            self.assertEqual(set(result.pairs[0]), expected)
            self.assertTrue(all(t.state != '取れる' for t in recognized if t.index not in expected))
            self.assertTrue(all(t.level is None for t in result.tiles))
            print('Attachment: faces=', len(result.tiles), 'south=', len(recognized),
                  'scores=', [round(t.confidence, 3) for t in recognized],
                  'ms=', round(result.elapsed_ms, 2))

    def test_second_board_pairs_automatically_at_three_scales(self):
        original = read_image(IMAGE.parent/'pair_report_board.png')
        with tempfile.TemporaryDirectory() as directory:
            write_image(Path(directory)/'five.png', original[178:288, 698:773])
            for scale in (.75, 1., 1.25):
                with self.subTest(scale=scale):
                    image = cv2.resize(original, None, fx=scale, fy=scale)
                    width, height = infer_size(image)
                    settings = Settings(tile_width=width, tile_height=height,
                        templates=[{'id':'five','path':'five.png'}])
                    result = Recognizer(settings, directory).analyze(image)
                    self.assertEqual(len(result.pairs), 1)
                    lookup = {t.index: t for t in result.tiles}
                    chosen = [lookup[i] for i in result.pairs[0]]
                    for centre in [(735*scale, 230*scale), (800*scale, 670*scale)]:
                        self.assertTrue(any(contains(t.rect, centre) for t in chosen))
                    self.assertFalse(any(t.access_confirmed for t in result.tiles))


if __name__ == '__main__':
    unittest.main()
