import unittest
from unittest.mock import Mock, patch
from mahjong_helper.auto_timing import AutoMeter
from mahjong_helper.ui import MainWindow, take_frame


class CaptureTiming(unittest.TestCase):
    def test_exclusive(self):
        meter = AutoMeter(iter(range(6)).__next__)
        take_frame(meter,'監視',take_frame,meter,'確認',lambda:None)
        meter.skip('省略')
        meter.finish()
        self.assertEqual(meter.by_purpose,{'監視':[3.,1],'確認':[0.,1]})
        self.assertEqual(meter.totals['画面取得'],3.)
        self.assertIn('省略　1回',meter.details())

    @patch('mahjong_helper.ui.batch_interval',return_value=0)
    @patch('mahjong_helper.ui.time.perf_counter',return_value=10)
    def test_stock_age(self,*_):
        w = Mock(batch_started=0,pending_pair_click=False)
        w.settings.check_failure = w.autoplay.halted = False
        w.autoplay.ticket = w.attempts.pending = None
        w.overlay.result = w.held_batch_result
        frame = object()
        MainWindow.resume_after_stock(w,frame,9.98)
        w.schedule_auto.assert_called_once()
        w.run_pair_batch.assert_not_called()
        MainWindow.resume_after_stock(w,frame,9.999)
        w.run_pair_batch.assert_called_once_with(verified=(frame,9.999))

    @patch('mahjong_helper.ui.active',return_value=True)
    @patch('mahjong_helper.ui.time.monotonic',return_value=8)
    def test_wait(self,*_):
        w = Mock(fast_window=None,batch_slots=[],busy=False,pending_pair_click=False)
        w.settings.failure_wait = .5
        w.attempts.pending.started = 7.8
        MainWindow.tick(w)
        w.submit_capture.assert_not_called()
        w.attempts.pending.started = 7.
        MainWindow.tick(w)
        w.submit_capture.assert_called_once()
