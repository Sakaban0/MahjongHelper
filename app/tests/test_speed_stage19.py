import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock,patch
import numpy as np
from PySide6.QtWidgets import QApplication,QComboBox,QCheckBox,QPushButton
from PySide6.QtCore import QTimer
from mahjong_helper import capture,projection,core
from mahjong_helper.ui import MainWindow
from tools.make_demo import make


def frame():
    image = np.full((120,160,3),60,np.uint8)
    image[40:80,60:100] = 210
    return capture.Frame(image,(0,0,160,120),(160,120))


class Stage19(TestCase):
    def test_local_missing_even_at_high_score(self):
        a,b,c = frame(),frame(),frame()
        b.image[60:64,80:84] = 0
        score,ok = capture.similarity(a,b,c)
        self.assertGreater(score,.999)
        self.assertFalse(ok)
        c.image[60:64,80:84] = 0
        self.assertTrue(capture.similarity(a,b,c)[1])
        c.image[:] = 0
        with self.assertRaises(ValueError):
            capture.similarity(a,b,c)

    @patch('mahjong_helper.capture.client_geometry',return_value=(0,0,160,120))
    def test_black_and_runtime_fallback(self,_):
        for mode in ('auto','bitblt'):
            p = capture.AdaptiveCapture(mode)
            p._capture=Mock(side_effect=[frame(),RuntimeError('black'),frame(),frame()])
            for _ in range(2):
                p.monitor(1,[0,0,1,1])
            self.assertFalse(p.fast)
            self.assertIn('BitBlt',p.reason)
            self.assertEqual(p.counts,[2,0,1])
            p.configure(mode)
            p._probe=Mock(return_value=(frame(),True,1.,32.,8.))
            p._capture=Mock(side_effect=[frame(),OSError('lost'),frame()])
            for _ in range(3):
                p.monitor(1,[0,0,1,1])
            self.assertEqual(p.counts,[2,1,1])
            self.assertFalse(p.fast)

    @patch('mahjong_helper.capture.client_geometry',return_value=(0,0,160,120))
    def test_periodic_and_target_change(self,_):
        p = capture.AdaptiveCapture()
        p._probe = Mock(side_effect=[(frame(),True,1.,30.,7.),
                                      (frame(),False,.7,30.,7.),(frame(),True,1.,6.,10.)])
        p._capture = Mock(side_effect=lambda *a,**kw:frame())
        for _ in range(13):
            p.monitor(1,[0,0,1,1])
        self.assertFalse(p.fast)
        self.assertEqual(p.counts,[2,11,1])
        p.monitor(2,[0,0,1,1])
        self.assertFalse(p.fast)
        self.assertEqual(p._probe.call_count,3)
        p.configure('printwindow')
        p.monitor(2,[0,0,1,1])
        self.assertEqual(p._probe.call_count,3)

    def test_throttle(self):
        policy=projection.DraftThrottle()
        for _ in range(3):
            policy.feedback(False)
        self.assertTrue(policy.suppress(1))
        self.assertTrue(policy.suppress(1))
        self.assertTrue(policy.suppress(2))
        self.assertFalse(policy.suppress(3))
        policy.feedback(False)
        self.assertEqual(policy.remaining,4)
        policy.feedback(True)
        self.assertFalse(policy.suppress(4))

    def test_disable_independent(self):
        w=Mock(settings=core.Settings(draft_enabled=False))
        MainWindow.start_draft(w)
        w.draft_pool.start.assert_not_called()
        self.assertTrue(w.settings.parallel_chain)

    def test_settings(self):
        app=QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            path=make(tmp)/'settings.json'
            w=MainWindow(path)
            try:
                w.timer.stop()
                w.number_timer.stop()
                def edit():
                    d=app.activeModalWidget()
                    try:
                        for combo in d.findChildren(QComboBox):
                            if combo.findData('printwindow')>=0:
                                combo.setCurrentIndex(combo.findData('printwindow'))
                        for box in d.findChildren(QCheckBox):
                            if '0キー中に仮認識' in box.text():
                                box.setChecked(False)
                    finally:
                        d.accept()
                QTimer.singleShot(0,edit)
                w.edit_settings()
                s=core.Settings.load(path)
                self.assertEqual(s.capture_mode,'printwindow')
                self.assertEqual(w.provider.mode,'printwindow')
                self.assertFalse(s.draft_enabled)
                self.assertTrue(s.parallel_chain)
            finally:
                w.close()
