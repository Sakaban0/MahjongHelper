import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import unittest
from unittest.mock import Mock, patch
import numpy as np
from mahjong_helper import autoplay, core
from mahjong_helper.auto_timing import AutoMeter, ChainTiming
from mahjong_helper.ui import MainWindow, alternate_pair
from tests.test_tray import board


class Stage14(unittest.TestCase):
    def test_timer_stats(self):
        m = AutoMeter()
        m.second(.05,.052)
        m.second(.05,.054)
        m.finish()
        m.second(.05,.09)
        self.assertIn('設定計 0.100秒',m.details())
        self.assertIn('平均 3.0ms／最大 4.0ms',m.details())

    def test_learning(self):
        c = ChainTiming()
        self.assertEqual(c.due(),0)
        c.last_sent = 3.
        c.confirmed(3.2,True)
        self.assertTrue(3 < c.due() < 3.16)
        last = c.delay
        c.confirmed(3.5,True)
        self.assertEqual(c.delay,last)
        c.confirmed(3.1,False)
        self.assertLess(c.delay,last)

    def test_tray_streak_and_stationary_face(self):
        s = core.Settings(stock_regions=[[0,0,1,1]],stock_capacity=2,
                          tile_width=70,tile_height=90)
        a = np.zeros((100,300,3),np.uint8)
        b = a.copy()
        b[20:26,10:130] = 240
        self.assertTrue(autoplay.transient_tray(a,b,s,[],a))
        self.assertFalse(autoplay.transient_tray(a,b,s,[],b))
        self.assertFalse(autoplay.transient_tray(a,b,s,[],None))
        b[10:85,10:72] = 240
        self.assertFalse(autoplay.transient_tray(a,b,s,[],a))

    def test_independent_only(self):
        r = board('東東西西',{0})
        s = core.Settings(stock_regions=[[0,.5,1,.5]],stock_capacity=4)
        image = np.full((200,300,3),220,np.uint8)
        image[10:25,88:100] = 0
        blocked = (r.tiles[:2],image,r,{},(1,2))
        candidate = (r.tiles[2:],image,r,{},(3,4))
        self.assertIs(alternate_pair(blocked,[blocked,candidate],image,s),candidate)
        self.assertIsNone(alternate_pair(blocked,[candidate],np.zeros_like(image),s))
        r.require_empty = (1,2)
        self.assertIsNone(alternate_pair(blocked,[candidate],image,s))

    @patch('mahjong_helper.ui.active',return_value=True)
    def test_no_stale_reorder(self,_):
        a,b = (None,None,None,None,(1,2)),(None,None,None,None,(3,4))
        w = Mock(generation=4,zero_held=True,running=True,pending_pair_click=False,
                 chain_stop=None,batch_slots=[a,b],tray_retry=(a,1.))
        w.autoplay.halted = w.autoplay.ticket = False
        MainWindow.alternate_ready(w,3,a,b)
        self.assertIs(w.batch_slots[0],a)
        w.zero_held = False
        MainWindow.alternate_ready(w,4,a,b)
        self.assertIs(w.batch_slots[0],a)
        w.zero_held = True
        MainWindow.alternate_ready(w,4,a,b)
        self.assertIs(w.batch_slots[0],b)
        w.schedule_auto.assert_called_once()
        w.click_snapshot_pair.assert_not_called()
