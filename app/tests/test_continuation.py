import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from threading import Event
import numpy as np
from PySide6.QtWidgets import QApplication
from mahjong_helper import continuation as chain
from mahjong_helper.core import Settings, Tile, Result
from mahjong_helper.capture import Frame
from mahjong_helper.ui import MainWindow
from tools.make_demo import make


def setup_board():
    tiles = [Tile(i,(50*i,0,50,70),name, state='取れる' if i in (0,5) else '判定不明',
                  visual={'complete_face':True}) for i,name in enumerate('ABCCBA')]
    a = np.zeros((140,300,3),np.uint8)
    a[:70] = 245
    a[15:55,20::50] = 0
    return a, Result(tiles,[(0,5)])


class Continuation(TestCase):
    def setUp(self):
        self.a,self.board = setup_board()
        self.s = Settings(search_depth=2)

    def predict(self):
        return chain.extend(self.board,self.board.pairs,self.a,self.a,self.s,lambda:False)

    def test_virtual_steps(self):
        entries = self.predict()
        self.assertEqual([e[-1] for e in entries],[(1,4),(2,3)])
        self.assertEqual(self.board.pairs,[(0,5)])
        live = self.a.copy()
        for _,_,b,_,pair in entries:
            self.assertFalse(chain.verify(self.a,live,b,pair,self.s))
            for i in b.require_empty:
                live[:70,50*i:50*i+50] = (0,85,0)
            self.assertTrue(chain.verify(self.a,live,b,pair,self.s))
            under = live.copy()
            under[:70,:50] = 245
            self.assertFalse(chain.verify(self.a,under,b,pair,self.s))
            changed = live.copy()
            changed[:70,50*pair[0]:50*pair[0]+50] = 0
            self.assertFalse(chain.verify(self.a,changed,b,pair,self.s))

    def test_blocked_and_stock(self):
        self.board.tiles[1].visual['gap_blocker'] = True
        self.assertFalse(self.predict())
        self.board.tiles[1].visual.pop('gap_blocker')
        self.s.stock_regions = [[0,.5,1,.5]]
        self.s.stock_capacity = 1
        self.assertFalse(self.predict())
        self.s.stock_capacity = 4
        _,_,b,_,p = self.predict()[0]
        live = self.a.copy()
        live[:70,:50] = live[:70,-50:] = 0
        live[80:130,:50] = 255
        self.assertFalse(chain.verify(self.a,live,b,p,self.s))

    def test_gui_queue(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            w = MainWindow(make(tmp)/'settings.json')
            try:
                w.timer.stop()
                w.number_timer.stop()
                w.settings = self.s
                self.s.pair_click_interval = 0
                self.s.auto_pair_trace = self.s.sound_enabled = self.s.check_failure = False
                w.running = w.zero_held = w.validated_frame = True
                w.hwnd = 1
                w.image = self.a
                w.result = w.overlay.result = self.board
                w.last_debug = (self.a,self.board)
                live = self.a.copy()
                w.frame = Frame(live,(0,0,300,140),(300,140))
                w.start_pair_batch()
                with patch('mahjong_helper.ui.active',return_value=True), patch.object(
                        w.provider,'capture',return_value=w.frame), patch(
                        'mahjong_helper.capture.pressed_pair_numbers',return_value={0}), patch(
                        'mahjong_helper.capture.click_pair',return_value=True) as click:
                    w.run_pair_batch()
                    w.plan_pool.waitForDone()
                    app.processEvents()
                    self.assertEqual([e[-1] for e in w.batch_slots],[(1,4),(2,3)])
                    w.run_pair_batch()
                    self.assertEqual(click.call_count,1)
                    for i in (0,1):
                        live[:70,50*i:50*i+50] = live[:70,250-50*i:300-50*i] = 0
                        w.run_pair_batch()
                    self.assertEqual(click.call_count,3)
                    self.assertFalse(w.batch_slots)
                    stop = w.chain_stop
                    w.cancel_chain()
                    w.chain_ready(0,stop,(self.predict(),None))
                    self.assertFalse(w.batch_slots)
            finally:
                w.close()
