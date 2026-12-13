from unittest import TestCase
from types import SimpleNamespace
import numpy as np
from mahjong_helper import projection,core,settling,autoplay,continuation
from tests.test_tray import board


class Stage17(TestCase):
    def setUp(self):
        self.s = core.Settings(stock_regions=[[0,.5,1,.5]],stock_capacity=4,
                               tile_width=36,tile_height=44)
        self.r = board('東東西西南南',set())
        self.a = np.full((200,300,3),40,np.uint8)
        for t in self.r.tiles:
            x,y,w,h = t.rect
            self.a[y:y+h,x:x+w] = 235
            self.a[y+8:y+26,x+14:x+22] = 20
        self.b = self.a.copy()
        self.b[:50,:80] = 40
        self.p = projection.Projection(self.r,self.r.tiles[:2],self.a,4,1.)

    def test_hold_and_auto_clear(self):
        r = board('東東西西',{0})
        p = projection.Projection(r,[r.tiles[1]],self.a,4,1.)
        self.assertEqual(p.expected,{})
        self.assertFalse(p.neutral)
        p = projection.Projection(r,[r.tiles[2]],self.a,4,1.)
        self.assertEqual(p.expected,{'東':1,'西':1})
        self.assertFalse(projection.Projection(r,[r.tiles[1]],self.a,1,1.).valid)
        r.tiles[0].pattern = None
        self.assertFalse(projection.Projection(r,[r.tiles[1]],self.a,4,1.).valid)

    def test_queue_guard(self):
        check = self.p.allowed
        self.assertTrue(check(self.r,(3,4),self.a,self.b,self.s,1.2))
        self.assertFalse(check(self.r,(3,4),self.a,self.a,self.s,1.2))
        self.assertFalse(check(self.r,(3,4),self.a,self.b,self.s,2.))
        self.assertFalse(check(self.r,(3,4),self.a.copy(),self.b,self.s,1.2))
        self.assertFalse(check(self.r,(1,2),self.a,self.b,self.s,1.2))
        self.assertFalse(check(self.r,(3,5),self.a,self.b,self.s,1.2))
        self.s.stock_capacity=1
        self.assertFalse(check(self.r,(3,4),self.a,self.b,self.s,1.2))

    def test_chain_removals(self):
        p = projection.Projection(self.r,self.r.tiles[2:4],self.a,4,1.2,self.p)
        self.assertEqual(p.removed,{1,2,3,4})
        self.assertEqual([t.index for t in p.survivors],[5,6])
        self.assertFalse(projection.Projection(self.r,self.r.tiles[:2],self.a,4,1.3,p).valid)

    def test_preview(self):
        live = self.b.copy()
        live[135:170,45:70] = 220
        live[70:90,180:210] = 220
        scene = SimpleNamespace(paths=[(195,80,190,110)],mask=np.zeros(self.a.shape[:2],np.uint8))
        preview = self.p.preview(live,self.s,scene)
        self.assertTrue(np.array_equal(preview,self.b))
        self.assertEqual(live[140,50,0],220)
        self.assertIsNone(self.p.preview(self.a,self.s,scene))

    def test_path(self):
        scene = settling.Scene(self.a,self.r.tiles)
        a,b = self.b.copy(),self.b.copy()
        a[50:70,130:155] = 230
        b[78:98,130:155] = 230
        scene.observe(a,self.s)
        self.assertTrue(scene.observe(b,self.s)[2])
        x,y,nx,ny = scene.paths[0]
        self.assertGreater(ny,y)
        self.assertFalse(scene.observe(b,self.s)[2])
        self.assertFalse(scene.paths)

    def test_cache_only(self):
        dest,src = core.RecognitionCache(),core.RecognitionCache()
        dest.signature=src.signature=('a',)
        src.faces[1] = ('東',1.,0.)
        src.inner_faces[2] = ('西',1.,0.)
        src.history['unconfirmed'] = 1
        self.assertEqual(projection.reuse_faces(dest,src),2)
        self.assertFalse(dest.history)
        dest.signature=('b',)
        src.faces[3] = None
        self.assertEqual(projection.reuse_faces(dest,src),0)
        self.assertNotIn(3,dest.faces)

    def test_only_moving_paper_can_use_fast_path(self):
        old,new = self.b.copy(),self.b.copy()
        old[130:164,15:40] = 240
        new[130:164,50:75] = 240
        def moving(previous):
            return projection.moving_tray(self.a,new,self.s,self.r.tiles,previous)
        self.assertFalse(moving(self.b))
        self.assertFalse(moving(new))
        self.assertTrue(moving(old))
        self.s.stock_capacity = 2
        self.assertFalse(moving(old))
