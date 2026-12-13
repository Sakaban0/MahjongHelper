"""Image-based accessibility tests with independent labelled geometry."""
import unittest
import cv2
import numpy as np

from mahjong_helper.core import Tile, Settings, Result, evaluate
from mahjong_helper.visual_access import infer_accessibility


def plate(image, x, y, w=60, h=80, depth=12):
    cv2.fillPoly(image, [np.array([(x+w, y), (x+w+depth, y+depth),
                                  (x+w+depth, y+h+depth), (x+w, y+h)])], (160, 160, 160))
    cv2.rectangle(image, (x+w+depth-1, y+depth), (x+w+depth, y+h+depth), (0, 120, 0), -1)
    cv2.fillPoly(image, [np.array([(x, y+h), (x+w, y+h), (x+w+depth, y+h+depth), (x+depth, y+h+depth)])], (150, 150, 150))
    cv2.rectangle(image, (x+depth, y+h+depth-1), (x+w+depth, y+h+depth), (0, 120, 0), -1)
    cv2.rectangle(image, (x, y), (x+w-1, y+h-1), (238, 238, 238), -1)
    cv2.circle(image, (x+w//2, y+h//2), 10, (0, 0, 100), 3)


class VisualAccessTests(unittest.TestCase):
    def image(self):
        return np.full((500, 700, 3), (100, 50, 20), np.uint8)

    def check(self, image, boxes):
        tiles = [Tile(i+1, box, 'same', 1.) for i, box in enumerate(boxes)]
        infer_accessibility(image, tiles, Settings())
        result = Result(tiles, [])
        evaluate(result, Settings(), certified=False)
        return result

    def test_isolated_faces_pair_automatically_without_layer_numbers(self):
        image = self.image()
        plate(image, 100, 100)
        plate(image, 300, 100)
        result = self.check(image, [(100, 100, 60, 80), (300, 100, 60, 80)])
        self.assertEqual(result.pairs, [(1, 2)])
        self.assertTrue(all(t.level is None for t in result.tiles))
        self.assertFalse(any(t.access_confirmed for t in result.tiles))

    def test_both_sides_and_half_shifted_side_not_claimed_free(self):
        for shift in (0, 40, -40, 77, -77):
            with self.subTest(shift=shift):
                image = self.image()
                plate(image, 100, 120)
                plate(image, 160, 120)
                plate(image, 220, 120+shift)
                # Independent ribs establish the body colour, even when the
                # subject's right body is partly hidden by the neighbour.
                plate(image, 400, 40)
                plate(image, 500, 180)
                plate(image, 400, 330)
                boxes = [(100, 120, 60, 80), (160, 120, 60, 80), (220, 120+shift, 60, 80),
                         (400, 40, 60, 80), (500, 180, 60, 80), (400, 330, 60, 80)]
                result = self.check(image, boxes)
                self.assertNotEqual(result.tiles[1].state, '取れる')

    def test_top_occlusion_is_withheld(self):
        image = self.image()
        plate(image, 100, 100)
        plate(image, 130, 80)
        result = self.check(image, [(100, 100, 60, 80), (130, 80, 60, 80)])
        self.assertFalse(result.pairs)
        self.assertNotEqual(result.tiles[0].state, '取れる')

    def test_unknown_pattern_is_never_paired(self):
        image = self.image()
        plate(image, 100, 100)
        plate(image, 300, 100)
        result = self.check(image, [(100, 100, 60, 80), (300, 100, 60, 80)])
        result.tiles[1].pattern = None
        evaluate(result, Settings(), certified=False)
        self.assertFalse(result.pairs)

    def test_image_border_is_not_assumed_empty(self):
        image = self.image()
        plate(image, 0, 100)
        plate(image, 60, 100)
        result = self.check(image, [(0, 100, 60, 80), (60, 100, 60, 80)])
        self.assertNotEqual(result.tiles[0].state, '取れる')

    def test_no_visible_rim_never_claimed_free(self):
        image = self.image()
        plate(image, 100, 100)
        image[100:108, 100:160] = (20, 20, 20)
        result = self.check(image, [(100, 100, 60, 80)])
        self.assertNotEqual(result.tiles[0].state, '取れる')


if __name__ == '__main__':
    unittest.main()
