import unittest
import numpy as np
from mahjong_helper import autoplay as auto
from mahjong_helper.core import Settings, Tile, Result


class ContinuousTests(unittest.TestCase):
    def setUp(self):
        self.s = Settings(stock_regions=[[0,0,1,.333]],stock_capacity=4)
        self.a = np.zeros((240,320,3),np.uint8)
        self.tiles = [Tile(i,(x,y,40,60),str(i%2),visual={'stock':i<2})
                      for i,(x,y) in enumerate([(5,5),(55,5),(5,120),(55,120)])]
        for t in self.tiles:
            x,y,w,h = t.rect
            self.a[y:y+h,x:x+w] = 230
            x += 5+15*(t.index%2)
            self.a[y+10:y+45,x:x+10] = 20
        self.r = Result(self.tiles,[(0,2),(1,3)])

    def test_dark_effect(self):
        b = self.a.copy()
        b[10:40,120:150] = 45
        self.assertFalse(auto.stock_unchanged(self.a,b,self.s))
        self.assertTrue(auto.same_tray(self.a,b,self.s,self.tiles))
        b[:70,:50] = 0
        self.assertFalse(auto.same_tray(self.a,b,self.s,self.tiles))

    def test_shift(self):
        partner,other,taken,_ = self.tiles
        b = self.a.copy()
        def locate():
            return auto.remaining_stock(self.a,b,self.s,self.r,taken,partner)
        self.assertIsNone(locate())
        b[120:180,:50] = 0
        self.assertIsNone(locate())
        b[:70,:50] = self.a[:70,50:100]
        b[:70,50:100] = 0
        pos = locate()
        self.assertEqual(pos,{1:partner.rect})
        q = auto.refresh_queue([(None,self.a,self.r,[],(1,3))],self.a,b,self.s,partner,pos)
        faces,ref,board,_,_ = q[0]
        self.assertEqual(faces[0].rect,partner.rect)
        self.assertEqual(other.rect,(55,5,40,60))
        self.assertEqual(board.pairs,[(1,3)])
        np.testing.assert_array_equal(ref[:70],b[:70])
        np.testing.assert_array_equal(ref[100:],self.a[100:])

    def test_moving_tray_and_capacity(self):
        self.s.tile_width,self.s.tile_height = 40,60
        previous = self.a.copy()
        previous[5:65,110:150] = 230
        current = self.a.copy()
        current[5:65,170:210] = 230
        check = auto.transient_tray
        self.assertFalse(check(self.a,current,self.s,[],None))
        self.assertFalse(check(self.a,current,self.s,[],current))
        self.assertTrue(check(self.a,current,self.s,self.tiles[:1],previous))
        self.assertFalse(check(self.a,current,self.s,self.tiles,previous))
        current[5:65,5:45] = 0
        self.assertFalse(check(self.a,current,self.s,self.tiles[:1],previous))

    def test_particles_without_new_slot(self):
        current = self.a.copy()
        current[10:75:4,110:280] = 230
        self.assertFalse(auto.same_tray(self.a,current,self.s,self.tiles))
        self.assertTrue(auto.transient_tray(self.a,current,self.s,self.tiles))

    def test_defer_only_once(self):
        from unittest.mock import Mock, patch
        from mahjong_helper.ui import MainWindow
        queue = [((),self.a,self.r,{},pair) for pair in self.r.pairs]
        w = Mock(batch_slots=queue, autoplay=auto.AutoPlay(), tray_retry=None)
        w.click_snapshot_pair.side_effect = [auto.RETRY_FACE,True,auto.RETRY_FACE]
        with patch('mahjong_helper.capture.pressed_pair_numbers',return_value={0}):
            for _ in range(3):
                MainWindow.run_pair_batch(w)
        self.assertEqual([c.args[3] for c in w.click_snapshot_pair.call_args_list],
                         [(0,2),(1,3),(0,2)])
        self.assertEqual(w.batch_slots,[])

    def test_score_digits_and_split_animation(self):
        self.s.tile_width,self.s.tile_height = 40,60
        ref = np.zeros_like(self.a)
        score = ref.copy()
        for x in range(10,150,30):
            score[10:25,x:x+12] = 255
        self.assertTrue(auto.transient_tray(ref,score,self.s,[]))
        moving = score.copy()
        for x in (10,55,100):
            moving[30:70,x:x+30] = 230
        self.assertTrue(auto.transient_tray(ref,moving,self.s,[],score))
        self.assertFalse(auto.transient_tray(ref,moving,self.s,[],moving))
        full = ref.copy()
        full[:70,:210] = 230
        self.assertFalse(auto.transient_tray(ref,full,self.s,[],score))

    def test_stationary_face_cannot_pass_by_changing_brightness(self):
        self.s.tile_width,self.s.tile_height = 40,60
        ref = np.zeros_like(self.a)
        before,after = ref.copy(),ref.copy()
        before[5:65,5:45] = 155
        after[5:65,5:45] = 240
        self.assertFalse(auto.transient_tray(ref,after,self.s,[],before))
