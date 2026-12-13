import unittest
from unittest.mock import patch
from mahjong_helper import planner
from mahjong_helper.core import Result, Settings, Tile


def example():
    tiles = [Tile(i+1,(76*x,95*y,75,92),name, state='取れる' if i!=1 else '判定不明',
                  visual={'complete_face':True}) for i,(x,y,name) in enumerate(
                      [(4,0,'六筒'),(5,0,'六筒'),(6,0,'四萬'),(0,3,'四萬')])]
    return Result(tiles,[(3,4)])


class SearchTests(unittest.TestCase):
    def test_sparse_route_and_recheck(self):
        r = example()
        s = Settings()
        planner.apply_plan(r,s,planner.search(r,s))
        self.assertEqual(r.plan_info['route'],[(3,4),(1,2)])
        self.assertTrue(r.plan_info['clear'])
        self.assertEqual(r.pairs,[(3,4)])
        self.assertEqual(r.tiles[1].state,'判定不明')
        ticket = planner.reserve(r,(3,4))
        self.assertIsNone(planner.confirm(ticket,r))
        after = Result(r.tiles[:2],[])
        self.assertIsNone(planner.confirm(ticket,after))
        after.tiles[1].state='取れる'
        after.tiles[1].index=8
        self.assertIsNone(planner.confirm(ticket,after))
        after.pairs=[(1,8)]
        self.assertEqual(planner.confirm(ticket,after),(1,8))
        after.tiles[0].pattern='七筒'
        self.assertIsNone(planner.confirm(ticket,after))

    def test_ambiguous_row(self):
        r=example()
        r.tiles[1].rect=(380,8,75,92)
        self.assertFalse(planner.search(r,Settings())[2]['clear'])

    def test_limits_and_cancel(self):
        r=example()
        self.assertFalse(planner.search(r,Settings(endgame=False, search_depth=1))[2]['clear'])
        self.assertTrue(planner.search(r,Settings(search_depth=1))[2]['clear'])
        with patch.object(planner,'perf_counter',side_effect=[1.,2.,2.]):
            p=planner.search(r,Settings())
        self.assertTrue(p[2]['timed_out'])
        self.assertEqual(planner.search(r,Settings(),lambda: True)[0],{})
        self.assertEqual(r.pairs,[(3,4)])

    def test_route_ranking_and_stock(self):
        r=example()
        r.tiles += [Tile(5,(0,0,75,92),'東',state='取れる',visual={'stock':True}),
                    Tile(6,(80,0,75,92),'東',state='取れる',visual={'stock':True})]
        r.pairs = [(5,6),(3,4)]
        r.candidate_pairs=r.pairs.copy()
        s=Settings(endgame=False,search_depth=2,pair_ranks={'chain':1,'stock':2})
        planner.apply_plan(r,s,planner.search(r,s))
        self.assertEqual(r.pairs[0],(3,4))
        s.pair_ranks={'stock':1,'chain':2}
        planner.apply_plan(r,s,planner.search(r,s))
        self.assertEqual(r.pairs[0],(5,6))

    def test_layer_and_unseen_blocker(self):
        r=example()
        for i,t in enumerate(r.tiles):
            t.visual.update(estimated_layer=0,half_grid=[2*i,0])
        self.assertTrue(planner.search(r,Settings())[2]['clear'])
        r.tiles[1].visual['gap_blocker']=[1,2,3,4]
        self.assertFalse(planner.search(r,Settings())[2]['clear'])
