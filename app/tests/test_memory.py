import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import combinations
import numpy as np
from mahjong_helper.core import (Settings, RecognitionCache, Tile, Result,
                                  prioritize_pairs, surfaces)
from mahjong_helper.memory import bridge_gaps, remember
from mahjong_helper.attempts import Attempts, save_attempt
from mahjong_helper.scoring import records


def tile(i, x, pattern='東'):
    return Tile(i,(x,0,40,50),pattern,.95,board_x=x/40,state='取れる',auto_access='free',
                visual=dict(estimated_layer=0,half_grid=[x//20,0],complete_face=True))


class MemoryTests(unittest.TestCase):
    def test_gap_requires_rim_and_base_level(self):
        im = np.full((80,120,3),(42,97,44),np.uint8)
        a,b=tile(1,0),tile(2,80)
        a.visual['left_blocked']=b.visual['right_blocked']=True
        bridge_gaps(im,[a,b])
        self.assertEqual(a.auto_access,'free')
        im[25:,40:80]=245
        b.visual['estimated_layer']=1
        bridge_gaps(im,[a,b])
        self.assertEqual(a.auto_access,'free')
        b.visual['estimated_layer']=0
        bridge_gaps(im,[a,b])
        self.assertEqual([t.auto_access for t in (a,b)],['unknown','unknown'])

    def test_history_needs_two_matching_frames(self):
        cache = RecognitionCache()
        im = np.full((80,120,3),230,np.uint8)
        a,b=tile(1,0),tile(2,40)
        a.visual['left_blocked']=True
        remember(cache,im,[a,b])
        remember(cache,im,[a,b])
        remember(cache,im,[a])
        self.assertEqual(a.auto_access,'unknown')
        self.assertIn('history_blocker',a.visual)
        im[:,40:80]=0
        a=tile(1,0)
        a.visual['left_blocked']=True
        remember(cache,im,[a])
        self.assertEqual(a.auto_access,'free')

    def test_disappearing_level_and_conflict(self):
        cache=RecognitionCache()
        im=np.zeros((80,120,3),np.uint8)
        a=tile(1,0)
        for _ in range(2):
            remember(cache,im,[a])
        a.visual.clear()
        a.visual['complete_face']=True
        a.pattern,a.confidence='西',.6
        remember(cache,im,[a])
        self.assertEqual(a.visual['estimated_layer'],0)
        self.assertEqual(a.auto_access,'unknown')

    def test_differential_matches_full(self):
        s=Settings(tile_width=40,tile_height=50)
        c=RecognitionCache()
        im=np.zeros((450,640,3),np.uint8)
        for i in range(1,11):
            x=45*i
            im[100:150,x:x+40]=243
            self.assertEqual(surfaces(im,s,c),surfaces(im,s))
        self.assertGreater(c.reused_masks,0)
        changed=im[50:200]
        self.assertEqual(surfaces(changed,s,c),surfaces(changed,s))

    def test_forecast(self):
        a,b,c,d,e=[tile(i+1,x) for i,x in enumerate([0,40,80,180,240])]
        b.state='判定不明'
        b.visual.update(left_blocked=True,right_blocked=True)
        r=Result([a,b,c,d,e],[(4,5),(1,3)])
        # Set the tie-breaker to prefer the other pair.
        a.board_x=10
        for key in ('gain','open'):
            prioritize_pairs(r,Settings(pair_ranks={key:1}))
            self.assertEqual(r.pairs[0],(1,3))

    def test_failed_pair_only_excluded_until_change(self):
        attempts=Attempts()
        s=Settings(tile_width=40,tile_height=50, failure_limit=2)
        im=np.full((80,180,3),245,np.uint8)
        tiles=[tile(i+1,i*40) for i in range(3)]
        pairs=list(combinations(range(1,4),2))
        for i in range(2):
            r=Result(tiles,pairs.copy())
            attempts.begin(im,r,(1,2),0,s)
            fail=attempts.resolve(im,r,s)
            self.assertIsNotNone(fail)
            self.assertEqual((1,2) in r.pairs,i==0)
            self.assertIn((1,3),r.candidate_pairs)
        with TemporaryDirectory() as root:
            save_attempt(Path(root),fail,im,s,.5)
            self.assertEqual(len(list(Path(root).rglob('*.png'))),3)
            self.assertEqual(records(Path(root)),[])
        r=Result(tiles[:2],[(1,2)])
        attempts.resolve(im,r,s)
        self.assertEqual(r.pairs,[(1,2)])
        attempts.begin(im,r,(1,2),0,s)
        self.assertIsNone(attempts.resolve(np.zeros_like(im),r,s))
