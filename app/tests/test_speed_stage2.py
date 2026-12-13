import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np

from mahjong_helper import core, jade
from mahjong_helper.ui import MainWindow


class SpeedStageTwo(unittest.TestCase):
    def test_border_reuse_and_pips(self):
        faces = []
        for rows in ((2,1,2), (2,2,2)):
            face = np.full((96,72,3), 255, np.uint8)
            for y,n in zip((22,48,74),rows):
                for x in ([36] if n == 1 else [22,50]):
                    cv2.circle(face,(x,y),8,(255,0,0),-1)
            faces.append(face)
        with TemporaryDirectory() as folder:
            s = core.Settings(auto_register=False)
            for i,label in enumerate(('五筒','六筒')):
                path = Path(folder)/f'{i}.png'
                path.write_bytes(cv2.imencode('.png',faces[i])[1].tobytes())
                s.templates.append(dict(id=label,path=path.name))
            r = core.Recognizer(s,folder)
            self.assertEqual(r.classify(faces[0])[0],'五筒')
            faces[0][:2] = 0
            self.assertEqual(r.classify(faces[0])[0],'五筒')
            self.assertEqual(r.inner_hits,1)
            self.assertEqual(r.classify(faces[1])[0],'六筒')
            self.assertEqual(r.inner_hits,1)

    def test_white_border_rechecked(self):
        jade._central_scores.cache_clear()
        jade._classify_face.cache_clear()
        face = np.full((50,40,3),250,np.uint8)
        with patch.object(jade,'_white_dragon',wraps=jade._white_dragon) as check:
            jade._classify_face(face.tobytes())
            face[2:5] = 0
            jade._classify_face(face.tobytes())
            self.assertEqual(check.call_count,2)
            self.assertEqual(jade._central_scores.cache_info().hits,1)

    def test_gate(self):
        gate = core.StabilityGate(core.Settings(stable_frames=3))
        a = np.zeros((160,240,3),np.uint8)
        self.assertEqual([gate.push(a) for _ in range(3)],['moving','moving','ready'])
        gate.reset()
        self.assertEqual([gate.push(a,fast=True) for _ in range(2)],['moving','ready'])
        gate.reset()
        gate.push(a,fast=True)
        a[0,0] = 1
        self.assertEqual(gate.push(a,fast=True),'moving')
        gate.reset()
        gate.settings.stable_frames = 4
        self.assertEqual([gate.push(a,fast=True) for _ in range(3)],['moving']*3)

    def test_auto_timer(self):
        s = core.Settings(interval_ms=100,stable_frames=3,check_failure=False)
        w = SimpleNamespace(settings=s,zero_held=True,autoplay=SimpleNamespace(ticket=None),
                            fast_window=None,timer=Mock(),gate=core.StabilityGate(s))
        w.end_fast_window = lambda: MainWindow.end_fast_window(w)
        tiles = [core.Tile(i,(50*i,0,50,70)) for i in range(2)]
        a = np.zeros((70,100,3),np.uint8)
        MainWindow.start_fast_window(w,a,tiles)
        w.timer.setInterval.assert_called_with(50)
        self.assertFalse(MainWindow.fast_sample(w,a))
        w.timer.setInterval.assert_called_with(100)
        for key,value in [('fast_settle',False),('check_failure',True),('interval_ms',400)]:
            with patch.object(s,key,value):
                MainWindow.start_fast_window(w,a,tiles)
                self.assertIsNone(w.fast_window)
