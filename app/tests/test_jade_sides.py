import unittest
from types import SimpleNamespace

import numpy as np

from mahjong_helper.jade import check_side_evidence


class JadeSides(unittest.TestCase):
    def test_paper_on_both_sides(self):
        image = np.full((300, 400, 3), 250, np.uint8)
        for side in (-1, 1):
            for level, dy, blocked, expected in [
                (0, 7, False, 'free'), (1, 7, False, 'unknown'),
                (0, 0, False, 'unknown'), (0, 7, True, 'unknown'),
                (None, 7, False, 'unknown'), (0, 42, False, 'unknown')
            ]:
                with self.subTest(side=side, level=level, dy=dy, blocked=blocked):
                    tile = SimpleNamespace(rect=(150, 90, 68, 85), pattern='東',
                        auto_access='free', visual=dict(estimated_layer=1, half_grid=[0, 0],
                        higher_blocker=False, left_blocked=blocked or side>0,
                        right_blocked=blocked or side<0))
                    other = SimpleNamespace(rect=(150+68*side+7, 90+dy, 68, 85),
                        visual=dict(estimated_layer=level, half_grid=[2*side, 0]))
                    check_side_evidence(image, tile, [tile, other])
                    self.assertEqual(tile.auto_access, expected)
