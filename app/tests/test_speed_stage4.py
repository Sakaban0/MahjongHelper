import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from PySide6.QtWidgets import QApplication
from mahjong_helper import core, visual_access
from mahjong_helper.ui import MainWindow
from tools.make_demo import make


class StageFour(unittest.TestCase):
    def setUp(self):
        self.settings = core.Settings(tile_width=60,tile_height=80,differential=True)
        self.cache = core.RecognitionCache()
        self.image = np.full((400,900,3),(35,80,18),np.uint8)
        self.rects = [(x,120,60,80) for x in (60,120,180,540,780)]
        for x,y,w,h in self.rects:
            self.image[y:y+h,x:x+w] = 248

    def access(self,cache):
        tiles = [core.Tile(i,r,'東') for i,r in enumerate(self.rects)]
        visual_access.infer_accessibility(self.image,tiles,self.settings,cache)
        return tiles

    def test_neighbour_release_and_detached_results(self):
        old = self.access(self.cache)
        self.assertNotEqual(old[1].auto_access,'free')
        old[-1].visual['overlaps'].append(99)
        self.rects.pop(2)
        self.image[120:200,180:240] = (35,80,18)
        now = self.access(self.cache)
        self.assertEqual(now,self.access(None))
        self.assertEqual(now[1].auto_access,'free')
        self.assertGreater(self.cache.reused_tiles,0)

    def test_separate_contour_regions(self):
        core.surfaces(self.image,self.settings,self.cache)
        self.image[110:210,40:125] = self.image[110:210,760:850] = (35,80,18)
        local = core.surfaces(self.image,self.settings,self.cache)
        self.assertGreaterEqual(self.cache.local_regions,2)
        self.assertEqual(local,core.surfaces(self.image,self.settings,core.RecognitionCache()))

    def test_hidden_table_and_mini(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            w = MainWindow(make(tmp)/'settings.json')
            try:
                w.number_timer.stop()
                w.zero_held = True
                w.settings.lookahead = False
                w.result = core.Result(self.access(None),[])
                w.canvas.set_image(self.image)
                w.show_result()
                self.assertTrue(w.table_pending)
                self.assertEqual(w.table.rowCount(),0)
                w.ensure_table()
                self.assertEqual(w.table.rowCount(),len(self.rects))
                with patch.object(w.mini,'isVisible',return_value=True), patch.object(
                        w.mini,'sync') as sync, patch('mahjong_helper.ui.time.monotonic',return_value=5.):
                    w.sync_mini()
                    w.sync_mini()
                    self.assertEqual(sync.call_count,1)
                    w.zero_held = False
                    w.sync_mini()
                    self.assertEqual(sync.call_count,2)
            finally:
                w.close()
