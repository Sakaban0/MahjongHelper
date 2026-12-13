import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch

import numpy as np
from mahjong_helper import capture,core


class FrameCheckTests(unittest.TestCase):
    def test_equivalence(self):
        rng = np.random.default_rng(423)
        for a in [np.zeros((0,0,3),np.uint8),np.full((70,80,3),140,np.uint8),
                  np.tile(np.array([5,7],np.uint8),300).reshape(10,20,3),
                  np.full((80,80,3),(20,50,70),np.uint8),
                  rng.integers(0,5,(50,90,3),dtype=np.uint8),
                  rng.integers(0,256,(100,80,3),dtype=np.uint8)[:,::2]]:
            self.assertEqual(bool(capture.empty_frame(a)),not a.size or a.max()<5 or a.std()<1)


@unittest.skipUnless(os.name=='nt','GDI only')
class ReusableSurfaceTests(unittest.TestCase):
    def setUp(self):
        original = capture.user
        self.user = Mock(IsWindow=lambda hwnd:True,IsIconic=lambda hwnd:False,
                         GetDC=lambda hwnd:original.GetDC(None),
                         ReleaseDC=lambda hwnd,dc:original.ReleaseDC(None,dc))
        self.user.PrintWindow.side_effect = lambda hwnd,dc,flags: capture.gdi.PatBlt(
            dc,0,0,40,30,0x00FF0062)
        user_patch = patch.object(capture,'user',self.user)
        geometry_patch = patch.object(capture,'client_geometry',return_value=(7,9,80,60))
        user_patch.start()
        self.geometry = geometry_patch.start()
        self.addCleanup(user_patch.stop)
        self.addCleanup(geometry_patch.stop)
        self.p = capture.PrintWindowCapture()
        self.addCleanup(self.p.close)

    def test_reuse_independent_frames_and_resize(self):
        first = self.p.capture(1,[0,0,1,1])
        pixels = self.p._pixels
        self.user.PrintWindow.side_effect = lambda hwnd,dc,flags: capture.gdi.PatBlt(
            dc,20,0,20,30,0x00FF0062)
        second = self.p.capture(1,[0,0,.5,1])
        self.assertIs(pixels,self.p._pixels)
        self.assertEqual(second.image.shape,(60,40,3))
        self.assertEqual(first.image[0,0,0],255)
        self.assertEqual(second.image[0,0,0],0)
        self.assertFalse(np.shares_memory(first.image,second.image))
        self.geometry.return_value = (7,9,100,60)
        self.p.capture(1,[0,0,1,1])
        self.assertIsNot(pixels,self.p._pixels)
        pixels = self.p._pixels
        self.p.capture(2,[0,0,1,1])
        self.assertIsNot(pixels,self.p._pixels)
        self.p.close()
        self.assertFalse(self.p._memory)

    def test_failed_or_empty_paint_must_not_return_old_image(self):
        self.p.capture(1,[0,0,1,1])
        for ok in [True,False]:
            self.user.PrintWindow.side_effect = lambda *args:ok
            with self.assertRaises(RuntimeError):
                self.p.capture(1,[0,0,1,1])
            self.assertIsNone(self.p._bitmap)
            self.assertIsNone(self.p._memory)


class TemplateWatchTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.file = self.root/'見本.png'
        a = np.full((80,60,3),240,np.uint8)
        a[10:40,20:30] = 10
        core.write_image(self.file,a)
        self.settings = core.Settings(templates=[dict(id='東',path=self.file.name)])
        self.cache = core.RecognitionCache()

    def reader(self):
        return core.Recognizer(self.settings,self.root,self.cache)

    def test_group_and_deletion(self):
        self.reader()
        self.settings.templates[0]['group']='変更'
        self.assertEqual(self.reader().groups['東'],'変更')
        self.file.unlink()
        with self.assertRaises(FileNotFoundError):
            self.reader()
        self.settings.templates.clear()
        self.assertFalse(self.reader().examples)

    def test_overwrite_invalidates_faces(self):
        self.reader()
        self.cache.faces['old']=1
        core.write_image(self.file,np.full((100,100,3),50,np.uint8))
        self.reader()
        self.assertFalse(self.cache.faces)

    @unittest.skipUnless(os.name=='nt','Windows notifications only')
    def test_warm_reader_and_expiration(self):
        initial=self.reader()
        with patch.object(Path,'stat',side_effect=AssertionError('redundant stat')):
            second=self.reader()
        self.assertEqual(initial.groups,second.groups)
        self.assertIsNot(initial.groups,second.groups)
        self.cache.template_watch.until=0
        with patch.object(Path,'stat',side_effect=OSError('check')):
            with self.assertRaises(OSError):
                self.reader()

    def test_fallback_when_watch_unavailable(self):
        with patch('mahjong_helper.template_watch.TemplateWatch.unchanged',return_value=False):
            self.reader()
            self.file.unlink()
            with self.assertRaises(FileNotFoundError):
                self.reader()
