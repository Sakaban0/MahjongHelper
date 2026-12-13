from unittest import TestCase
from types import SimpleNamespace as NS
from unittest.mock import patch, Mock
import numpy as np
from mahjong_helper import observations,core
from mahjong_helper.window_stream import WindowStream


class Stage22(TestCase):
    def setUp(self):
        self.settings = core.Settings(stock_regions=[[0,0,.5,.2]])
        self.image = np.full((120,160,3),50,np.uint8)
        self.image[40:70,40:60] = 225
        self.frame = NS(image=self.image,evidence=(1.01,1.06,self.image.copy(),
                        (np.zeros((64,96,3),np.uint8),)))
        self.local = NS(start=1.,rects=[(20,20,80,90)])
        self.scene = NS(mask=np.zeros((120,160),np.uint8))
        self.scene.mask[:24,:80] = 255

    def test_local_guards(self):
        def proof(t=1.07):
            return observations.stable(self.frame,self.local,self.scene,self.settings,t)
        self.assertTrue(proof())
        self.assertFalse(proof(1.3))
        self.image[100:105,130:135] = 66
        self.assertIn('背景',proof())
        for y,x,value in [(30,30,55),(10,10,55),(110,110,190),(41,41,210)]:
            old = self.image[y,x].copy()
            self.image[y,x] = value
            self.assertIsNone(proof())
            self.image[y,x] = old
        self.frame.evidence[-1][0][:] = 100
        self.assertIsNone(proof())

    @patch('mahjong_helper.window_stream.monotonic')
    def test_after_click(self,clock):
        stream = WindowStream(42,(0,0,160,120),[0,0,1,1])
        raw = np.full((120,160,4),50,np.uint8)
        raw[:,:,:3] = self.image
        for i in range(8):
            clock.return_value = 2+i*.02
            stream.receive(NS(width=160,height=120,timespan=i,frame_buffer=raw))
        self.assertEqual(len(stream.history),5)
        self.assertTrue(hasattr(stream.read(2.01),'evidence'))
        clock.return_value = 2.16
        stream.receive(NS(width=160,height=120,timespan=8,frame_buffer=raw))
        self.assertFalse(hasattr(stream.read(2.15),'evidence'))
        stream.close()
        self.assertFalse(stream.history)

    def test_retry_only_affected_areas(self):
        p = Mock()
        after = self.image.copy()
        p.hint.return_value = (1.05,after)
        board = NS(require_empty=[3],tiles=[NS(index=3,rect=(40,40,20,30))])
        def blocked(t=1.06):
            return observations.retry_blocked(p,42,self.settings,(0,None,board,None,(1,2)),
                                               (1.,self.image,(1,2)),t)
        after[100,100]=0
        self.assertTrue(blocked())
        self.assertFalse(blocked(1.12))
        after[45,45]=0
        self.assertFalse(blocked())
        after[45,45]=225
        after[10,10]=0
        self.assertFalse(blocked())

    @patch('mahjong_helper.autoplay.remaining_stock')
    def test_stock_deadline(self,remaining):
        p = Mock()
        timing = NS(next_stock=1.10)
        match = (1.,self.image,None,None,None)
        def due(t):
            return observations.stock_due(p,42,self.settings,match,timing,t)
        p.hint.return_value = (1.04,self.image)
        remaining.return_value = {}
        self.assertTrue(due(1.05))
        p.hint.return_value = (1.11,self.image)
        remaining.return_value = None
        self.assertFalse(due(1.12))
        self.assertTrue(due(1.16))
        p.hint.return_value = None
        self.assertTrue(due(1.11))
