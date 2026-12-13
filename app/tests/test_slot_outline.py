import unittest
import numpy as np
from mahjong_helper import core, visual_access


class SlotOutlineTests(unittest.TestCase):
    def test_outline_and_unknown(self):
        board = np.full((100,80,3),(25,60,10),np.uint8)
        board[:,[0,-1]] = board[[0,-1]] = (90,210,255)
        rect = (0,0,80,100)
        self.assertTrue(core.empty_stock_outline(board,rect))
        board[10:90,10:70] = 210
        self.assertFalse(core.empty_stock_outline(board,rect))
        unknown = core.Tile(3,rect,visual={'stock':True})
        self.assertEqual(core.stock_pairs([unknown],[(1,2)],4),[])

    def test_isolated_only(self):
        s = core.Settings(tile_width=69,tile_height=85)
        def run(offset=67,third=False,background=1.,rim=.96):
            tiles = [core.Tile(i,(80+i*offset,20,69,86),'三筒',
                     visual=dict(rim=[rim]*4,overlaps=[1-i],left_background=background,
                                 right_background=1.)) for i in range(2)]
            if third:
                tiles.append(core.Tile(2,(11,20,69,86),visual={'overlaps':[]}))
            visual_access.resolve_isolated_seams(tiles,s)
            return [t.auto_access for t in tiles[:2]]
        self.assertEqual(run(),['free','free'])
        for opts in [dict(offset=66),dict(third=True),dict(background=.8),dict(rim=.85)]:
            self.assertEqual(run(**opts),['unknown','unknown'])
