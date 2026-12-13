import unittest
from unittest.mock import patch
import numpy as np

from mahjong_helper import jade, jade_native
from tests.test_speed_stage7 import framed_white, legacy_pigment


class NativeTests(unittest.TestCase):
    def test_optional(self):
        with patch.object(jade_native,'lib',None):
            self.assertTrue(jade._white_dragon(framed_white()))
            self.assertFalse(jade._white_dragon(np.zeros((50,40,3),np.uint8)))

    @unittest.skipUnless(jade_native.lib, 'optional Windows x64 DLL')
    def test_boundary_conditions(self):
        faces = np.stack([framed_white() for _ in range(256)])
        for i,face in enumerate(faces):
            center = face[13:37,10:30]
            center[:12] = i
            center[12:] = 190
        extra = []
        for count in (7,8,16,17):
            for color in ((250,0,0),(0,0,250)):
                face = framed_white()
                face[13,10:10+count] = color
                extra.append(face)
        faces = np.concatenate([faces,extra])[::-1]
        flags,inks = jade_native.analyze(faces,True)
        np.testing.assert_array_equal(flags,jade._white_flags(faces))
        for f,ink in zip(faces,inks):
            np.testing.assert_array_equal(ink,legacy_pigment(f[5:-5,4:-4]))

    @unittest.skipUnless(jade_native.lib, 'optional Windows x64 DLL')
    def test_random_and_invalid(self):
        rng = np.random.default_rng(3)
        faces = rng.integers(0,256,(128,50,40,3),dtype=np.uint8)
        flags,inks = jade_native.analyze(faces,True)
        np.testing.assert_array_equal(flags,jade._white_flags(faces))
        for f,ink in zip(faces,inks):
            np.testing.assert_array_equal(ink,legacy_pigment(f[5:-5,4:-4]))
        with self.assertRaises(ValueError):
            jade_native.analyze(faces[:,:,:39])
        with self.assertRaises(ValueError):
            jade_native.ink(faces[0].astype(float))
