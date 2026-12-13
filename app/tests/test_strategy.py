import unittest

from mahjong_helper import planner
from mahjong_helper.core import Result, Settings, Tile


def simulate(rows, pairs, **options):
    tiles = []
    for y, row in enumerate(rows):
        for x, name in enumerate(row):
            tiles.append(Tile(len(tiles)+1, (60*x, 80*y, 58, 78), name,
                              board_x=x, board_y=y, level=0,
                              state='取れる' if x in (0, len(row)-1) else '取れない'))
    r = Result(tiles, pairs)
    s = Settings(endgame=False, search_depth=2, search_ms=100,
                 show_chain=True, preview_steps=3, **options)
    planner.apply_plan(r, s, planner.search(r, s))
    return r


class StrategyTests(unittest.TestCase):
    def test_display_does_not_extend_reservation(self):
        r = simulate(['東西南北北南西東'], [(1, 8)])
        self.assertEqual(r.preview_paths[1, 8], [(1, 8), (2, 7), (3, 6), (4, 5)])
        self.assertEqual(len(planner.reserve(r, (1, 8))), 2)
        self.assertEqual(r.pairs, [(1, 8)])

    def test_warning_excludes_last_pair(self):
        self.assertEqual(simulate(['東西南東'], [(1, 4)]).danger_pairs, {(1, 4)})
        self.assertFalse(simulate(['東東'], [(1, 2)]).danger_pairs)

    def test_stock_limits(self):
        rows = ['東西南北', '中西白發']
        self.assertIsNone(simulate(rows, []).advice)
        region = [(0, 200, 150, 80)]
        self.assertIsNone(simulate(rows, [], stock_regions=region, stock_capacity=1).advice)
        self.assertIsNone(simulate(rows, [], stock_regions=region, suggest_stock=False).advice)
        self.assertIsNone(simulate(rows, [], stock_regions=region, stock_capacity=2).advice)
        self.assertIsNone(simulate(rows, [], stock_regions=region, stock_capacity=3).advice)
        r = simulate(rows, [], stock_regions=region, stock_capacity=4)
        self.assertEqual(r.advice['move'], [1, 5])
        self.assertEqual(set(r.advice['pair']), {2, 6})
        self.assertEqual(r.pairs, [])
        self.assertEqual(r.routes, {})

    def test_preserve_slot_for_match(self):
        region = [(0, 200, 150, 80)]
        self.assertIsNone(simulate(['東東西'], [], stock_regions=region, stock_capacity=1).advice)
        r = simulate(['東東西'], [], stock_regions=region, stock_capacity=2)
        self.assertEqual(r.advice['move'], [1])
        self.assertEqual(r.advice['recovery'], 1)
