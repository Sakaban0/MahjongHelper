import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from unittest import TestCase
from unittest.mock import Mock,patch
import numpy as np

from mahjong_helper import settling,core,continuation
from mahjong_helper.ui import MainWindow
from mahjong_helper.auto_timing import AutoMeter


class Stage16(TestCase):
    def setUp(self):
        self.s = core.Settings(tile_width=48,tile_height=60,stock_regions=[[.25,0,.5,.2]])
        self.im = np.full((400,500,3),40,np.uint8)
        self.t = core.Tile(1,(100,230,48,60))
        self.im[230:290,100:148] = 210

    def test_stationary_and_flying(self):
        scene = settling.Scene(self.im,[self.t])
        a = self.im.copy()
        a[130:160,270:300] = 220
        a[200:230,320:350] = 220
        self.assertFalse(scene.observe(a,self.s)[2])
        self.assertFalse(scene.observe(a.copy(),self.s)[2])
        b = a.copy()
        b[380:390,:10] = 60
        self.assertFalse(scene.observe(b,self.s)[2])
        b = b.copy()
        b[200:230,320:350] = 40
        b[165:195,300:330] = 220
        self.assertTrue(scene.observe(b,self.s)[2])
        self.assertFalse(scene.observe(b,self.s)[2])

    def test_background_only(self):
        scene = settling.Scene(self.im,[self.t])
        scene.observe(self.im,self.s)
        a = self.im.copy()
        a[300:310,350:365] = 70
        a[245:260,120:135] = 40
        a[300:355,160:200] = 240
        shown,_,_ = scene.observe(a,self.s)
        self.assertEqual(shown[303,355,0],40)
        self.assertEqual(a[303,355,0],70)
        self.assertEqual(shown[250,125,0],40)
        self.assertEqual(shown[310,165,0],240)

    def test_tray_changes(self):
        scene = settling.Scene(self.im,[self.t])
        scene.observe(self.im,self.s)
        b = self.im.copy()
        b[20:50,150:180] = (45,100,35)
        normalized,state,_ = scene.observe(b,self.s)
        self.assertTrue(scene.ready)
        self.assertEqual(state,'effect')
        self.assertTrue(np.array_equal(normalized,self.im))
        b = b.copy()
        b[20:70,150:190] = 220
        normalized,state,_ = scene.observe(b,self.s)
        self.assertTrue(scene.ready)
        self.assertEqual(state,'changed')
        self.assertTrue(np.array_equal(normalized,b))

    def test_protect_held_ink(self):
        t = core.Tile(3,(150,10,48,60),visual={'stock':True})
        a = self.im.copy()
        a[10:70,150:198] = 250
        a[25:50,170:180] = 0
        b = a.copy()
        b[25:50,170:180] = 60
        self.assertFalse(settling.tray_effect(a,b,self.s,[t]))

    def test_heatmap(self):
        out = settling.heatmap(self.im,{(3,2):80,(4,2):110})
        self.assertFalse(np.array_equal(self.im,out))
        self.assertTrue(np.array_equal(self.im[200:],out[200:]))
        self.assertEqual(self.im[110,210,0],40)

    @patch('mahjong_helper.ui.active',return_value=True)
    @patch('mahjong_helper.ui.settling.fork_cache',return_value=core.RecognitionCache())
    def test_expired_local_does_not_prevent_draft(self,*_):
        w = Mock(source='live',zero_held=True,busy=False,batch_slots=[],generation=1,
                 pending_pair_click=False,settings=self.s,local_check=None,image=self.im,
                 draft_serial=0,auto_meter=AutoMeter())
        w.autoplay.ticket = w.autoplay.halted = w.attempts.pending = None
        w.draft_pool.activeThreadCount.return_value = 0
        w.gate.count = 2
        with patch('mahjong_helper.ui.AnalyzeJob'):
            MainWindow.start_draft(w)
            MainWindow.start_draft(w)
        w.draft_pool.start.assert_called_once()
        self.assertEqual(w.auto_meter.saved['仮認識開始'],1)
