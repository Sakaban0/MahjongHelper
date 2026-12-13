from unittest import TestCase
from unittest.mock import patch,Mock
from types import SimpleNamespace as NS
from collections import Counter
import numpy as np
from mahjong_helper import capture,core,autoplay


class Stage21(TestCase):
    def setUp(self):
        self.roi = [0,0,1,1]
        self.img = np.full((120,160,3),40,np.uint8)
        self.frame = capture.Frame(self.img,(0,0,160,120),(160,120))
        self.img[5:35,5:25] = 230
        self.img[12:23,12:18] = 50
        self.settings = core.Settings(stock_capacity=4,stock_regions=[[0,0,1,.4]])
        self.board = NS(tiles=[NS(index=i,visual={'stock':i==1},pattern=name,rect=(5,5,20,30))
                               for i,name in enumerate(['A','B','B'],1)])

    def test_mask_and_local_loss(self):
        other = capture.Frame(self.img.copy(),self.frame.screen_rect,(160,120))
        other.image[:40,:40] = 0
        self.assertFalse(capture.similarity(self.frame,other,self.frame)[1])
        self.assertTrue(capture.similarity(self.frame,other,self.frame,[[0,0,.25,.4]])[1])

    @patch('mahjong_helper.capture.active',return_value=True)
    @patch('mahjong_helper.capture.client_geometry',return_value=(0,0,160,120))
    @patch('mahjong_helper.window_stream.WindowStream')
    def test_recover(self,ctor,*_):
        p = capture.AdaptiveCapture('wgc')
        p._capture = Mock(return_value=self.frame)
        stream = ctor.return_value
        stream.key = (42,self.frame.screen_rect,tuple(self.roi))
        stream.error = ''
        stream.received = 10
        stream.read.return_value = capture.Frame(self.img+20,self.frame.screen_rect,(160,120))
        def grab():
            return p.monitor_live(42,self.roi)
        self.assertIs(grab(),self.frame)
        self.assertFalse(p.unchanged_since(0,self.img,42,self.roi))
        self.assertEqual(p._capture.call_count,2)
        p.retry_at = 0
        stream.read.return_value = self.frame
        grab()
        grab()
        self.assertEqual(p.stream_count,1)
        stream.error = 'closed'
        grab()
        grab()
        ctor.assert_called_once()
        stream.error = ''
        p.retry_at = 0
        grab()
        self.assertEqual(p.events['再接続成功'],1)
        p.close()

    def test_tray(self):
        shifted = np.roll(self.img,2,axis=1)
        def check():
            return autoplay.tracked_tray(self.img,shifted,self.settings,self.board,(2,3))
        self.assertTrue(check())
        self.settings.stock_capacity = 2
        self.assertFalse(check())
        self.settings.stock_capacity = 4
        shifted[5:35,50:70] = 220
        self.assertFalse(check())
        shifted[:40] = 40
        self.assertFalse(check())

    def test_migration_and_reason(self):
        s = core.Settings(capture_mode='bitblt')
        s.validate()
        self.assertEqual(s.capture_mode,'auto')
        self.assertEqual(autoplay.stock_reason(Counter('A'),Counter('B')),'柄グループ相違')
        self.assertEqual(autoplay.stock_reason(Counter('A'),Counter()),'実測枚数が少ない')
