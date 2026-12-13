import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import tempfile
import time
import unittest
from unittest.mock import patch
from PySide6.QtWidgets import QApplication
from mahjong_helper.auto_timing import AutoMeter
from mahjong_helper.capture import Frame
from mahjong_helper.ui import MainWindow
from tests.test_continuation import setup_board
from tools.make_demo import make


class AutoTiming(unittest.TestCase):
    def test_overlap_and_release_mid_job(self):
        tick = [0.]
        meter = AutoMeter(lambda:tick[0])
        meter.wait('次ペア待ち')
        tick[0] = 1
        def capture():
            tick[0] = 4
            meter.finish()
            tick[0] = 9
        def analyze():
            tick[0] = 2
            meter.measure('画面取得',capture)
        meter.measure('画像認識',analyze)
        meter.finish()
        self.assertEqual(meter.elapsed,4.)
        self.assertEqual(sum(meter.totals.values()),4.)
        self.assertEqual(meter.totals['画像認識'],1.)
        self.assertEqual(meter.totals['次ペア待ち'],1.)
        self.assertEqual(meter.largest,'画面取得')
        self.assertIn('50.0%',meter.details())

    def test_debug_only_and_deadline(self):
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            w = MainWindow(make(tmp)/'settings.json')
            try:
                w.timer.stop()
                w.number_timer.stop()
                w.running = True
                w.hwnd = 1
                w.source = 'live'
                w.settings.sound_enabled = w.settings.auto_pair_trace = False
                w.settings.lookahead = w.settings.auto_stock = w.settings.check_failure = False
                w.settings.pair_click_interval = 0
                w.settings.batch_pair_interval = .5
                w.settings.adaptive_batch = False
                down = set()
                with patch('mahjong_helper.ui.active',return_value=True), patch(
                        'mahjong_helper.capture.pressed_pair_numbers',side_effect=lambda:down.copy()), patch(
                        'mahjong_helper.capture.click_pair',return_value=True) as click:
                    w.number_keys_down = set()
                    w.settings.debug_mode = False
                    w.overlay.result = None
                    down.add(0)
                    w.poll_pair_keys()
                    self.assertIsNone(w.auto_meter)
                    down.clear()
                    w.poll_pair_keys()
                    self.assertTrue(w.auto_report.isHidden())
                    w.settings.debug_mode = True
                    a,b = setup_board()
                    w.frame = Frame(a,(0,0,300,140),(300,140))
                    w.image = a
                    w.last_debug = (a,b)
                    w.result = w.overlay.result = b
                    w.validated_frame = True
                    w.batch_started = time.monotonic()
                    down.add(0)
                    w.poll_pair_keys()
                    self.assertTrue(w.batch_wake.isActive())
                    click.assert_not_called()
                    w.batch_started -= 1
                    with patch.object(w.provider,'capture',return_value=w.frame):
                        w.wake_auto()
                    click.assert_called_once()
                    down.clear()
                    w.wake_auto()
                    self.assertFalse(w.batch_wake.isActive())
                    self.assertFalse(w.auto_report.isHidden())
                    self.assertEqual(w.last_auto_meter.sent,1)
                    self.assertEqual(w.last_auto_meter.counts['画面取得'],1)
                    self.assertEqual(w.last_auto_meter.counts['クリック送信'],1)
                    w.wake_auto()
                    click.assert_called_once()
            finally:
                w.close()
