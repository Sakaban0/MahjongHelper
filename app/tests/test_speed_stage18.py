import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from PySide6.QtWidgets import QApplication
from mahjong_helper import core,settling,projection
from mahjong_helper.ui import MainWindow
from mahjong_helper.capture import Frame
from mahjong_helper.auto_timing import AutoMeter
from tools.make_demo import make


class Stage18(unittest.TestCase):
    def setUp(self):
        self.im = np.full((200,300,3),40,np.uint8)
        self.s = core.Settings(tile_width=50,tile_height=70,stock_regions=[[0,0,1,.4]])
        self.tile = core.Tile(1,(20,105,50,70))

    def test_reasons(self):
        b = self.im.copy()
        b[10,40] = 230
        self.assertEqual(settling.compare_draft(self.im,b,self.s,[self.tile]),'保有のみ')
        b[115,45] = 210
        self.assertEqual(settling.compare_draft(self.im,b,self.s,[self.tile]),'牌面と保有の変化')
        self.s.ignored_regions = [[0,0,1,.4]]
        self.assertEqual(settling.compare_draft(self.im,b,self.s,[self.tile]),'牌面変化')

    def test_slot_rules(self):
        b = self.im.copy()
        b[10:18,35:45] = [20,160,190]
        self.assertTrue(projection.clear_slots(self.im,b,self.s,[]))
        self.assertFalse(projection.clear_slots(self.im,b,self.s,[core.Tile(1,(30,0,40,60),visual={'stock':True})]))
        b[15,40] = 224
        self.assertFalse(projection.clear_slots(self.im,b,self.s,[]))

    def test_exact_cache_hits_are_unique(self):
        a,b = core.RecognitionCache(),core.RecognitionCache()
        src = core.Recognizer(self.s,Path('.'),a)
        dest = core.Recognizer(self.s,Path('.'),b)
        crop = self.im[:70,:50].copy()
        key = (self.s.threshold,self.s.ambiguity_margin,self.s.auto_register,core.image_key(crop))
        a.faces[key] = ('東',.95,.01)
        self.assertEqual(projection.reuse_faces(b,a),1)
        for _ in range(3):
            self.assertEqual(dest.classify(crop)[0],'東')
        self.assertEqual(dest.import_hits,1)
        m = AutoMeter()
        m.imports(added=2)
        m.imports(used=dest.import_hits)
        m.finish()
        self.assertIn('1/2件（50.0%）',m.details())

    @patch('mahjong_helper.ui.active',return_value=True)
    def test_light_draft_rechecks_new_stock(self,_):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            path = make(tmp)
            outputs = []
            class TestWindow(MainWindow):
                def analyzed(self,token,image,result):
                    outputs.append(result)
                    self.busy = False
            w = TestWindow(path/'settings.json')
            try:
                w.timer.stop()
                w.number_timer.stop()
                w.source = 'live'
                w.hwnd = 1
                w.running = w.zero_held = True
                w.settings.remember_size = False
                w.settings.check_failure = False
                w.settings.stock_regions = [[0,0,1,.23]]
                w.image = core.read_image(next(path.glob('board_*.png')))
                h,b = w.image.shape[:2]
                new_tile = core.read_image(next((path/'templates').glob('*.png')))[:80,:60]
                core.Recognizer(w.settings,w.base,w.cache)
                w.image[:int(.23*h)] = 35
                w.frame = Frame(w.image,(0,0,b,h),(b,h))
                w.auto_meter = AutoMeter()
                w.gate.count = 2
                w.start_draft()
                self.assertTrue(w.draft.draft_board_only)
                w.draft_pool.waitForDone()
                app.processEvents()
                w.image[5:85,10:70] = new_tile
                w.validated_frame = True
                self.assertTrue(w.accept_draft(),(w.image.shape,w.auto_meter.saved))
                w.pool.waitForDone()
                app.processEvents()
                expected = core.Recognizer(w.settings,w.base).analyze(w.image)
                signature=lambda r: ([(t.rect,t.state,t.pattern) for t in r.tiles],r.pairs)
                self.assertEqual(signature(outputs[0]),signature(expected))
                self.assertTrue(any(t.visual.get('stock') for t in expected.tiles))
                self.assertEqual(w.auto_meter.saved['仮認識採用・保有再照合'],1)
            finally:
                w.close()
