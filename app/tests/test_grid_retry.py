import unittest
from unittest.mock import patch
import numpy as np

from mahjong_helper.alternate import fit_grid
from mahjong_helper.core import Tile


class GridRetryTests(unittest.TestCase):
    def board(self, dx, dy):
        return [Tile(i+1, (round(80+x*dx), round(100+y*dy), 69, 85))
                for i,(x,y) in enumerate((x,y) for x in range(0,17,2) for y in (0,3,7,9))]

    def test_wide_board_with_narrow_pitch(self):
        tiles = self.board(66.65, 83.49)
        slots, _, geometry = fit_grid(tiles, 'jade', (70,85))
        self.assertEqual(len(slots),len(tiles))
        self.assertAlmostEqual(geometry[0],66.65,delta=.2)
        self.assertAlmostEqual(geometry[1],83.49,delta=.2)

    def test_normal_fit_skips_retry(self):
        tiles = self.board(69,86.4)
        with patch('mahjong_helper.alternate.np.arange', wraps=np.arange) as calls:
            self.assertIsNotNone(fit_grid(tiles,'jade',(70,85)))
            self.assertFalse(any(c.args in ((940,980),(800,1161,2)) for c in calls.call_args_list))

    def test_incoherent_or_sparse_board_remains_unfitted(self):
        rng = np.random.default_rng(82)
        tiles = [Tile(i+1, (*map(int,xy),69,85)) for i,xy in enumerate(rng.integers(0,1200,(45,2)))]
        self.assertIsNone(fit_grid(tiles,'jade',(70,85)))
        self.assertIsNone(fit_grid(tiles[:8],'jade',(70,85)))

    def test_large_bevel_retry_preserves_boxes(self):
        tiles = self.board(60,60*74.4/59.4)
        boxes = [t.rect for t in tiles]
        slots, _, geometry = fit_grid(tiles,'jade',(70,85))
        self.assertEqual(len(slots),len(tiles))
        self.assertAlmostEqual(geometry[0],60,delta=.2)
        self.assertEqual(boxes,[t.rect for t in tiles])

    def test_borderline_requires_two_axes_and_low_residual(self):
        from mahjong_helper.alternate import _supported_jade_fit, PROJECTIONS
        geometry = np.array(PROJECTIONS['jade'])
        grid = np.array([(i%5,i//5) for i in range(27)])
        accepted = np.arange(27)<20
        def check(error=0):
            points = grid*geometry[:2]/2 + [error,0]
            fit = (None,np.zeros(2),1.,np.zeros(27,dtype=int),grid,accepted)
            return _supported_jade_fit(points,geometry,fit)
        self.assertTrue(check(1))
        self.assertFalse(check(2.5))
        accepted[19] = False
        self.assertFalse(check())
        accepted[19] = True
        grid[1] = grid[0]
        self.assertFalse(check())
        grid[:,0] = np.arange(27)
        grid[:,1] = 0
        self.assertFalse(check())

    def test_borderline_sparse_rejected(self):
        from mahjong_helper.alternate import _supported_jade_fit, PROJECTIONS
        geometry = np.array(PROJECTIONS['jade'])
        grid = np.array([(i%4,i//4) for i in range(16)])
        fit = (None,np.zeros(2),1.,np.zeros(16,dtype=int),grid,np.arange(16)<12)
        self.assertFalse(_supported_jade_fit(grid*geometry[:2]/2,geometry,fit))
