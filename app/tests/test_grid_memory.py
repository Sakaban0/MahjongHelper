import unittest
from unittest.mock import patch
import numpy as np
from mahjong_helper.core import RecognitionCache, Result, Settings, Tile
from mahjong_helper.jade import calibrated_grid, lower_neighbor, read_jade


class GridMemoryTests(unittest.TestCase):
    def setUp(self):
        self.cache = RecognitionCache()
        self.size = (70,85)
        self.tiles = [Tile(i+1,(50+round(i%5*66.65),50+round(i//5*83.49),65,82),'東')
                      for i in range(15)]

    def test_subset_and_reset(self):
        self.assertIsNotNone(calibrated_grid(self.tiles,self.size,self.cache))
        subset = self.tiles[1:7]
        slots,_,_ = calibrated_grid(subset,self.size,self.cache)
        self.assertTrue(self.cache.grid_reused)
        self.assertEqual(len(slots),len(subset))
        for tile in subset:
            x,y,w,h = tile.rect
            tile.rect = (x+16,y,w,h)
        self.assertIsNone(calibrated_grid(subset,self.size,self.cache))
        self.assertFalse(self.cache.grid_reused)
        self.assertIsNone(self.cache.jade_grid)

    def test_one_outlier_forces_refit(self):
        calibrated_grid(self.tiles,self.size,self.cache)
        self.tiles[-1].rect=(335,218,65,82)
        calibrated_grid(self.tiles,self.size,self.cache)
        self.assertFalse(self.cache.grid_reused)
        self.assertIsNone(self.cache.jade_grid)

    def test_visible_step_requires_matching_lower_cell(self):
        image=np.zeros((200,300,3),np.uint8)
        image[:]=(20,80,25)
        image[50:132,100:165]=250
        image[55:141,171:240]=250
        t=Tile(1,(100,50,65,82),'東',visual=dict(estimated_layer=1,half_grid=[0,0],
                  higher_blocker=False,right_blocked=False))
        n=Tile(2,(171,53,69,86),'南',visual=dict(estimated_layer=0,half_grid=[2,0]))
        self.assertTrue(lower_neighbor(t,[t,n],1,image))
        n.visual['estimated_layer']=1
        self.assertFalse(lower_neighbor(t,[t,n],1,image))
        n.visual['estimated_layer']=0
        image[50:55,171:240]=250
        self.assertFalse(lower_neighbor(t,[t,n],1,image))

    def test_local_changes_invalidate_only_affected_probes(self):
        image=np.full((380,480,3),240,np.uint8)
        def scan():
            result=Result(self.tiles,[],face_size=self.size)
            self.cache.reused_probes=0
            read_jade(image,result,Settings(lock_method=True,differential=True),self.cache)
            return self.cache.reused_probes
        with patch('mahjong_helper.jade.classify',return_value=(None,False)) as classify:
            self.assertEqual(scan(),0)
            before=classify.call_count
            self.assertGreater(before,0)
            self.assertEqual(scan(),before)
            self.assertEqual(classify.call_count,before)
            image[96,95]=0
            reused=scan()
            self.assertGreater(reused,0)
            self.assertLess(reused,before)
            self.assertEqual(classify.call_count,2*before-reused)

    def test_clipped_width_needs_step_and_confident_face(self):
        def scan(confidence, step):
            image=np.zeros((350,490,3),np.uint8)
            image[:]=(20,80,25)
            image[50:134,150:210]=250
            image[50+step:134,90:150]=250
            image[44:126,212:277]=250
            partial=Tile(1,(150,50,60,84),'南',confidence=confidence,visual={'rim':[1]*4})
            other=Tile(2,(212,44,65,82),'北')
            grid=({(2,2,0):other},np.array([155,56]),np.array([66.65,83.49,-5.,-6.]))
            with patch('mahjong_helper.jade.calibrated_grid',return_value=grid),patch(
                    'mahjong_helper.jade.classify',return_value=(None,False)):
                read_jade(image,Result([partial,other],[],face_size=self.size),Settings())
            return partial.rect[2]
        self.assertEqual(scan(.95,6),65)
        self.assertEqual(scan(.85,6),60)
        self.assertEqual(scan(.95,0),60)

    def test_image_anchors_allow_jitter_and_reject_redeal(self):
        a=np.zeros((350,480,3),np.uint8)
        for t in self.tiles:
            x,y,w,h=t.rect
            a[y:y+h,x:x+w] = 220
            a[y+20:y+60,x+15:x+45] = 15
        calibrated_grid(self.tiles,self.size,self.cache,a)
        subset=self.tiles[1:8]
        for t in subset:
            x,y,w,h=t.rect
            t.rect=(x+1,y,w,h)
        calibrated_grid(subset,self.size,self.cache,a)
        self.assertTrue(self.cache.grid_reused)
        self.assertEqual(self.cache.grid_matches,7)
        self.assertIsNone(calibrated_grid(subset,self.size,self.cache,255-a))
        self.assertFalse(self.cache.grid_reused)
        self.assertEqual(self.cache.grid_matches,0)

    def test_partial_layout_reuses_only_known_outlier(self):
        a=np.full((350,480,3),200,np.uint8)
        self.tiles[-1].rect=(335,218,65,82)
        calibrated_grid(self.tiles,self.size,self.cache,a)
        self.assertIsNotNone(self.cache.jade_grid)
        subset=self.tiles[8:]
        cells,_,_=calibrated_grid(subset,self.size,self.cache,a)
        self.assertTrue(self.cache.grid_reused)
        self.assertNotIn(self.tiles[-1],cells.values())
        a[218:300,335:400]=10
        self.assertIsNone(calibrated_grid(subset,self.size,self.cache,a))

    def test_size_change_disables_grid_memory(self):
        a=np.full((350,480,3),200,np.uint8)
        calibrated_grid(self.tiles,self.size,self.cache,a)
        self.assertIsNone(calibrated_grid(self.tiles[:7],(85,110),self.cache,a))
        self.assertFalse(self.cache.grid_reused)
