import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import unittest
from unittest.mock import Mock, patch
import numpy as np
from mahjong_helper import core
from mahjong_helper.auto_timing import AutoMeter, StockTiming
from mahjong_helper.ui import MainWindow, SettlePrediction, predict_capture


class AdaptiveCapture(unittest.TestCase):
    def test_local_only_veto(self):
        p = SettlePrediction()
        before = np.zeros((80,160,3),np.uint8)
        tiles = [core.Tile(i,(10+60*i,5,60,70)) for i in range(2)]
        after = before.copy()
        after[:,:70] = 128
        self.assertTrue(p.local_wait(before,after,tiles,.06))
        after[:] = 110
        self.assertFalse(p.local_wait(before,after,tiles,.11))
        after[:] = 180
        self.assertTrue(p.local_wait(before,after,tiles,.17))
        self.assertFalse(p.local_wait(before,after,tiles,.23))
        self.assertFalse(p.local_wait(before,before,tiles,.28))
        self.assertFalse(p.local_wait(before,after[:40],tiles,.1))

    def test_no_old_sample(self):
        p = SettlePrediction()
        p.begin(1.)
        p.observe(.9,1,False)
        p.observe(1.2,3,True)
        self.assertEqual(p.delay,24)
        for i in range(12):
            p.begin(i)
            p.observe(i+.4,1,False)
            p.observe(i+.5,3,True)
        self.assertEqual(p.delay,200)

    def test_predict_switch(self):
        self.assertTrue(predict_capture(core.Settings()))
        for field in ['fast_settle','early_capture','predict_settle','check_failure']:
            self.assertFalse(predict_capture(core.Settings(**{field:field=='check_failure'})))

    def test_stock_learning(self):
        s = StockTiming()
        s.begin(1.,True)
        self.assertAlmostEqual(s.next_stock,1.045)
        s.miss(1.79,1.)
        self.assertLessEqual(s.next_stock,1.8)
        s.success(1.,1.21)
        self.assertGreater(s.delay,.045)
        s.begin(2.,False)
        self.assertEqual(s.next_stock,2.)
        s.defer(2.295,2.30)
        self.assertEqual(s.next_retry,2.30)
        s.reset()
        self.assertEqual(s.next_retry,0)

    def test_meter_counts(self):
        m = AutoMeter()
        m.retry('保有領域の変化')
        m.finish()
        m.retry('保有領域の変化')
        self.assertIn('保有領域の変化　1回',m.details())
        self.assertEqual(m.counts['画面取得'],0)

    @patch('mahjong_helper.ui.time.monotonic',return_value=2.)
    def test_expired_stock_falls_back(self,_):
        w = Mock()
        w.autoplay.quick_match = (1.,None,None,None,None)
        MainWindow.check_queued_stock(w)
        self.assertIsNone(w.autoplay.quick_match)
        self.assertIsNone(w.batch_slots)
        w.provider.capture.assert_not_called()
        w.gate.reset.assert_called_once()
