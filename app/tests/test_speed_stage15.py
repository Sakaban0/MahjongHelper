import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
import numpy as np
from PySide6.QtWidgets import QApplication
from mahjong_helper import core, settling, continuation
from mahjong_helper.auto_timing import AutoMeter
from mahjong_helper.capture import Frame
from mahjong_helper.ui import MainWindow
from tests.test_continuation import setup_board
from tools.make_demo import make


class Stage15(unittest.TestCase):
    def test_wait_and_overlap(self):
        t = [0.]
        m = AutoMeter(lambda:t[0])
        m.wait('盤面安定待ち')
        t[0] = 1.
        m.stability('保有領域の変化',[(0,0)])
        t[0] = 3.
        def capture():
            t[0] = 5.
        m.measure('画像認識',m.measure,'画面取得',capture)
        m.finish()
        self.assertEqual(m.overlap,2.)
        self.assertEqual(sum(m.stable_times.values()),m.totals['盤面安定待ち'])
        self.assertEqual(m.stable_times['保有領域の変化'],2.)
        self.assertIn('横0〜12.5%',m.details())

    def test_motion(self):
        s = core.Settings(stock_regions=[[0,0,.25,.25]])
        a = np.zeros((128,192),np.uint8)
        b = a.copy()
        b[:12,:12] = 200
        self.assertEqual(settling.motion(a,b,s,[],a.shape),('保有領域の変化',[(0,0)]))
        b[60:80,90:110] = 200
        self.assertEqual(settling.motion(a,b,s,[(85,55,115,90)],a.shape)[0],'取得牌周辺の変化')

    def test_local_and_remote(self):
        before,board = setup_board()
        s = core.Settings()
        check = settling.LocalCheck(1,0,before,[board.tiles[0],board.tiles[-1]])
        b = before.copy()
        b[:,:50] = b[:,250:] = 0
        self.assertEqual(check.sample(b,s,.05),'first')
        c = b.copy()
        c[115:,130:160] = 220
        self.assertEqual(check.sample(c,s,.10),'stable')
        self.assertFalse(settling.equal_pixels(b,c,s))
        gate = core.StabilityGate(s)
        gate.push(b,fast=True)
        self.assertEqual(gate.push(c,fast=True),'moving')
        s.ignored_regions = [[0,.8,1,.2]]
        self.assertTrue(settling.equal_pixels(b,c,s))
        self.assertIsNone(check.sample(c,s,.75))

    def test_chain_causes(self):
        before,board = setup_board()
        s = core.Settings()
        board.require_empty = (0,5)
        f = continuation.verification_issue
        self.assertEqual(f(before,before,board,(1,4),s),'消去位置が空いていない')
        after = before.copy()
        after[:,:50] = after[:,250:] = 0
        self.assertIsNone(f(before,after,board,(1,4),s))
        after[:,50:100] = 0
        self.assertEqual(f(before,after,board,(1,4),s),'候補牌の絵柄・位置の変化')

    @patch('mahjong_helper.ui.active',return_value=True)
    def test_real_draft(self,_):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            path = make(tmp)
            w = MainWindow(path/'settings.json')
            try:
                w.timer.stop()
                w.number_timer.stop()
                w.source = 'live'
                w.hwnd = 1
                w.running = w.zero_held = True
                w.image = core.read_image(next(path.glob('board_*.png')))
                h,b = w.image.shape[:2]
                w.frame = Frame(w.image,(0,0,b,h),(b,h))
                w.settings.check_failure = False
                w.settings.remember_size = False
                w.auto_meter = AutoMeter()
                baseline = core.Recognizer(w.settings,w.base,w.cache).analyze(w.image)
                for mode in ('same','different','release','generation'):
                    w.generation += 1
                    w.local_check = settling.LocalCheck(w.generation,0,w.image,[])
                    w.zero_held = True
                    w.validated_frame = False
                    with patch.object(w,'analyzed') as accepted, patch.object(w,'submit_analysis') as fallback:
                        w.start_draft()
                        self.assertIsNotNone(w.draft)
                        self.assertIsNot(w.cache,w.draft.cache)
                        self.assertFalse(w.draft.waiting)
                        w.validated_frame = True
                        if mode == 'different':
                            original = w.image
                            w.image = w.image.copy()
                            w.image[0,0] ^= 255
                            self.assertFalse(w.accept_draft())
                            w.image = original
                        else:
                            self.assertTrue(w.accept_draft())
                            if mode == 'release':
                                w.zero_held = False
                                w.finish_auto_meter()
                            if mode == 'generation':
                                w.generation += 1
                        w.draft_pool.waitForDone()
                        app.processEvents()
                        if mode == 'same':
                            accepted.assert_called_once()
                            self.assertEqual(accepted.call_args.args[-1].pairs,baseline.pairs)
                        else:
                            accepted.assert_not_called()
                        if mode == 'release':
                            fallback.assert_called_once()
                        self.assertFalse(w.busy)
            finally:
                w.close()
