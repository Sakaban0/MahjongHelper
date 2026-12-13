import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import time
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from PySide6.QtWidgets import QApplication
from mahjong_helper import core
from mahjong_helper.capture import Frame
from mahjong_helper.ui import MainWindow, SettlePrediction
from tools.make_demo import make


class StageFive(TestCase):
    def test_serial_parallel_equivalence(self):
        image = np.zeros((650,900,3),np.uint8)
        s = core.Settings(tile_width=60,tile_height=80)
        a,b = core.RecognitionCache(),core.RecognitionCache()
        with patch('mahjong_helper.core.os.cpu_count',return_value=4):
            for x in (30,700,200,800):
                image[200:280,x:x+60] = 250
                s.parallel_masks = False
                expected = core.surfaces(image,s,a)
                s.parallel_masks = True
                self.assertEqual(core.surfaces(image,s,b),expected)
        self.assertTrue(expected)

    def test_prediction_needs_confirmation_and_expires(self):
        p = SettlePrediction()
        p.begin(0)
        p.observe(.02,1,False)
        p.observe(.16,1,False)
        self.assertEqual(p.delay,24)
        p.observe(.21,2,True)
        self.assertGreater(p.delay,24)
        delay = p.delay
        p.begin(1)
        p.observe(1.1,1,False)
        p.observe(2,3,True)
        self.assertEqual(p.delay,delay)

    def test_early_frame_is_evidence_only(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch('mahjong_helper.ui.active',return_value=True):
            w = MainWindow(make(tmp)/'settings.json')
            try:
                w.number_timer.stop()
                w.settings = core.Settings(interval_ms=100,stable_frames=3,check_failure=False)
                w.gate = core.StabilityGate(w.settings)
                w.hwnd = 1
                w.running = w.zero_held = True
                a = np.zeros((120,200,3),np.uint8)
                a[10:90,10:140] = 250
                b = np.zeros_like(a)
                tiles = [core.Tile(i,(10+i*65,10,65,80)) for i in range(2)]
                w.frame = Frame(a,(0,0,200,120),(200,120))
                fresh = Frame(b,w.frame.screen_rect,w.frame.client_size)
                w.start_fast_window(a,tiles)
                w.batch_slots = [1]
                w.schedule_prefetch()
                self.assertFalse(w.early_timer.isActive())
                w.batch_slots = []
                w.schedule_prefetch()
                w.early_timer.stop()
                with patch.object(w.provider,'capture',return_value=fresh):
                    w.prefetch_board()
                    w.early_pool.waitForDone()
                    app.processEvents()
                self.assertIsNotNone(w.early_sample)
                self.assertEqual(w.gate.count,0)
                sample = w.early_sample
                w.capture_started = sample[1]+.01
                w.apply_prefetch(fresh)
                self.assertEqual(w.gate.count,0)
                w.capture_started = sample[1]+.04
                w.early_sample = sample
                w.generation += 1
                w.apply_prefetch(fresh)
                self.assertEqual(w.gate.count,0)
                w.generation -= 1
                w.zero_held = False
                w.early_sample = sample
                w.apply_prefetch(fresh)
                self.assertEqual(w.gate.count,0)
                w.zero_held = True
                w.early_sample = sample
                w.apply_prefetch(fresh)
                self.assertEqual(w.gate.count,1)
                self.assertEqual(w.gate.push(b,fast=True),'ready')
                w.gate.reset()
                w.early_sample = sample
                w.apply_prefetch(fresh)
                self.assertEqual(w.gate.push(a,fast=True),'moving')
            finally:
                w.close()
