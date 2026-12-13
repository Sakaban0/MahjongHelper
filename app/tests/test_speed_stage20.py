import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from unittest import TestCase
from unittest.mock import patch,Mock
from types import SimpleNamespace
from time import monotonic
import numpy as np
from mahjong_helper import capture,core
from mahjong_helper.window_stream import WindowStream


class Stage20(TestCase):
    def setUp(self):
        self.roi = [0,0,1,1]
        self.geom = (5,7,160,120)
        self.raw = np.full((120,160,4),40,np.uint8)
        self.raw[20:80,40:120] = 180
        self.frame = capture.Frame(self.raw[:,:,:3].copy(),self.geom,(160,120))
        self.input = SimpleNamespace(width=160,height=120,timespan=1,frame_buffer=self.raw)
        self.stream = WindowStream(42,self.geom,self.roi)

    def test_unique_after_click_and_age(self):
        self.stream.receive(self.input)
        self.assertIsNone(self.stream.read(monotonic()))
        got = self.stream.read()
        self.assertTrue(np.array_equal(got.image,self.frame.image))
        self.raw[:]=0
        self.assertGreater(got.image.max(),0)
        self.assertIsNone(self.stream.read())
        self.stream.receive(self.input)
        self.assertIsNone(self.stream.read())
        self.stream.latest = (monotonic()-.2,2,self.frame)
        self.assertIsNone(self.stream.read())

    def test_resize_black(self):
        self.input.width = 123
        self.stream.receive(self.input)
        self.assertTrue(self.stream.error)
        self.input.width = 160
        self.raw[:]=0
        stream = WindowStream(42,self.geom,self.roi)
        stream.receive(self.input)
        with self.assertRaises(ValueError):
            stream.read()

    @patch('mahjong_helper.capture.active',return_value=True)
    @patch('mahjong_helper.capture.client_geometry',return_value=(5,7,160,120))
    @patch('mahjong_helper.window_stream.WindowStream')
    def test_monitor_and_fallback(self,ctor,*_):
        p=capture.AdaptiveCapture('wgc')
        p._capture=Mock(return_value=self.frame)
        stream=ctor.return_value
        stream.key=self.stream.key
        stream.received=10
        stream.error=''
        stream.read.return_value=self.frame
        p.monitor_live(42,self.roi)
        p.monitor_live(42,self.roi)
        self.assertEqual(p.stream_count,1)
        stream.error='closed'
        p.monitor_live(42,self.roi)
        self.assertIsNone(p.stream)
        self.assertEqual(p.counts[2],1)
        stream.close.assert_called_once()
        p.monitor_live(42,self.roi)
        ctor.assert_called_once()
        p.close()

    @patch('mahjong_helper.capture.active',return_value=True)
    @patch('mahjong_helper.capture.client_geometry',return_value=(5,7,160,120))
    @patch('mahjong_helper.window_stream.WindowStream')
    def test_bitblt_priority(self,ctor,*_):
        p=capture.AdaptiveCapture('bitblt')
        p._capture=Mock(return_value=self.frame)
        p._probe=Mock(side_effect=RuntimeError('blank'))
        stream=ctor.return_value
        stream.key=self.stream.key
        stream.received=5
        stream.error=''
        stream.read.return_value=self.frame
        p.monitor_live(42,self.roi)
        ctor.assert_not_called()
        p.monitor_live(42,self.roi)
        stream.start.assert_called_once()
        p.suspend()
        stream.close.assert_called_once()
        p.close()

    def test_ignored_changes_and_freshness(self):
        p=capture.AdaptiveCapture()
        p.stream=self.stream
        self.stream.receive(self.input)
        old=self.frame.image.copy()
        old[:8,:8]=0
        self.assertFalse(p.unchanged_since(0,old,42,self.roi))
        self.assertTrue(p.unchanged_since(0,old,42,self.roi,[[0,0,.1,.1]]))
        self.assertFalse(p.unchanged_since(monotonic(),old,42,self.roi,[[0,0,.1,.1]]))
        self.assertFalse(p.unchanged_since(0,old,43,self.roi,[[0,0,.1,.1]]))
        p.close()

    def test_settings(self):
        core.Settings(capture_mode='wgc').validate()
