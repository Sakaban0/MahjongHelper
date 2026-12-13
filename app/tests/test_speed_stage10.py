import unittest
from unittest.mock import patch
import numpy as np
from mahjong_helper import core, jade
from tests.test_speed_stage7 import circles


class CpuAndReuseTests(unittest.TestCase):
    def test_limits(self):
        for n in (None,1,2,4,6,8,12,16,28,64):
            cv,workers = core.cpu_budget(n)
            self.assertTrue(1 <= cv <= min(8,n or 1))
            self.assertTrue(1 <= workers <= min(3,n or 1))
        with patch.object(core.cv2,'getNumThreads',return_value=1), patch.object(
                core.cv2,'setNumThreads') as apply:
            core.configure_cpu()
            apply.assert_called_once_with(1)

    def test_duplicates_and_ties(self):
        a,b,c = (10,10,60,80),(12,10,60,80),(90,10,60,80)
        self.assertEqual(core.suppress([b,a,b,a,c,c],(60,80)),[b,c])
        self.assertEqual(core.intersection(a,c),0)

    def test_pip_cache_is_content_based(self):
        jade._circle_pixels.cache_clear()
        face = circles(5)
        self.assertEqual(jade.circle_count(face),'五筒')
        self.assertEqual(jade.circle_count(face.copy()),'五筒')
        self.assertEqual(jade._circle_pixels.cache_info().hits,1)
        face[:] = circles(6)
        self.assertEqual(jade.circle_count(face),'六筒')

    def test_no_shaded_candidate_skips_glyphs(self):
        image = np.zeros((300,400,3),np.uint8)
        image[20:100,20:80] = 255
        board = core.Result([core.Tile(1,(20,20,60,80),'東')],[],face_size=(60,80))
        with patch.object(jade,'glyph') as glyph:
            jade.recover_shaded_faces(image,board)
            glyph.assert_not_called()

    def test_identical_unknowns_keep_order(self):
        rng = np.random.default_rng(3)
        face = rng.integers(0,256,(80,60,3),dtype=np.uint8)
        board = np.tile(face,(1,4,1))
        tiles = [core.Tile(i,(60*i,0,60,80)) for i in range(4)]
        settings = core.Settings(tile_width=60,tile_height=80)
        core.Recognizer(settings,'.').discover_patterns(board,tiles,settings)
        self.assertTrue(tiles[0].pattern)
        self.assertEqual(len(set(t.pattern for t in tiles)),1)
