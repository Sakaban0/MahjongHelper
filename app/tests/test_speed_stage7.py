import unittest
import cv2
import numpy as np

from mahjong_helper import jade


def legacy_pigment(patch):
    color = patch.astype(np.float32)
    chroma = color.max(axis=2) - color.min(axis=2)
    pigment = np.maximum(0,250-color) * (chroma > 32)[:,:,None]
    b,g,r = color.transpose(2,0,1)
    pigment[((r>235)&(g>180)&(b<146)) | ((g>207)&(r<115)&(b>107)&(b<163))] = 0
    return pigment


def framed_white():
    face = np.full((50,40,3),245,np.uint8)
    for x in (2,28):
        for y in (2,37):
            face[y:y+3,x:x+10] = (240,30,30)
    return face


def circles(n):
    crop = np.full((60,48,3),245,np.uint8)
    for y,color in [(13,(20,20,230)),(30,(230,20,20)),(46,(20,170,20))]:
        for x in ([24] if n==5 and y==30 else [13,35]):
            cv2.circle(crop,(x,y),5,color,-1)
    return crop


class BatchFaces(unittest.TestCase):
    def test_exact_pigment_at_thresholds(self):
        values = [0,32,33,107,108,114,115,145,146,162,163,180,181,207,208,235,236,249,250,255]
        patch = np.stack(np.meshgrid(values,values,values),axis=-1).astype(np.uint8).reshape(-1,20,3)
        np.testing.assert_array_equal(jade._pigment(patch),legacy_pigment(patch))

    def test_frame_and_center(self):
        white = framed_white()
        plain = np.full_like(white,245)
        marked = white.copy()
        marked[19:29,12:22] = (240,25,20)
        overflow = np.full_like(white,(255,240,255))
        faces = np.stack([white,plain,marked,overflow])
        self.assertEqual(jade._white_flags(faces).tolist(),[True,False,False,False])
        self.assertEqual([jade._white_dragon(f) for f in faces],[True,False,False,False])

    def test_batch_matches_individual_faces_and_order(self):
        self.assertEqual([jade.circle_count(circles(n)) for n in (5,6)],['五筒','六筒'])
        faces = np.random.default_rng(8).integers(0,256,(8,50,40,3),dtype=np.uint8)
        faces[1] = framed_white()
        for i,n in enumerate((5,6),2):
            faces[i] = cv2.resize(circles(n),(40,50),interpolation=cv2.INTER_AREA)
        for size in range(1,9):
            batch = faces[:size][::-1]
            expected = tuple(jade._classify_face(f.tobytes()) for f in batch)
            self.assertEqual(jade._shifted_faces(batch.tobytes()),expected)
            for f in batch:
                pigment = legacy_pigment(f[5:-5,4:-4])
                np.testing.assert_array_equal(jade._glyph(f),jade._normalize(pigment))
