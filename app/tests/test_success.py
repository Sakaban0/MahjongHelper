import tempfile
import unittest
from pathlib import Path

import numpy as np

from mahjong_helper import scoring, success
from mahjong_helper.core import Tile,Result


class SuccessTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((120,360,3),np.uint8)
        self.tiles = [Tile(i+1,(60*i,0,55,80),name) for i,name in enumerate('東東南西北白')]
        for tile in self.tiles:
            x,y,w,h = tile.rect
            self.image[y:y+h,x:x+w] = 245
            self.image[y+15:y+60,x+20:x+35] = 15
        self.before = Result(self.tiles,[(1,2)])
        self.after = Result(self.tiles[2:],[])
        self.current = self.image.copy()
        self.current[:,:120] = 0
        self.attempt = success.snapshot(self.image,self.before,self.tiles[:2],True)
        self.now = self.attempt[0]+1

    def test_verified_pair_kept_out_of_scoring(self):
        sample = success.verify(self.attempt,self.current,self.after,self.now)
        self.assertIsNotNone(sample)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            success.save(root,[sample,sample],1)
            records = success.recent(root)
            self.assertEqual(len(records),1)
            self.assertFalse(records[0][1]['verified_by_user'])
            self.assertEqual(len(success.recent(root,records[0][0])),4)
            self.assertEqual(scoring.records(root),[])

    def test_missed_detection_one_click_and_stale(self):
        self.assertIsNone(success.verify(self.attempt,self.image,self.after,self.now))
        partial = self.image.copy()
        partial[:,:60] = 0
        self.assertIsNone(success.verify(self.attempt,partial,self.after,self.now))
        self.assertIsNone(success.verify(self.attempt,self.current,self.before,self.now))
        self.assertIsNone(success.verify(self.attempt,self.current,self.after,self.now+20))
        self.assertIsNone(success.verify(self.attempt,self.current[:90],self.after,self.now))

    def test_new_board_and_unexpected_stock_rejected(self):
        self.assertIsNone(success.verify(self.attempt,np.zeros_like(self.current),self.after,self.now))
        self.after.tiles[0].visual['stock'] = True
        self.assertIsNone(success.verify(self.attempt,self.current,self.after,self.now))

    def test_stock_match(self):
        self.tiles[0].visual['stock'] = True
        attempt = success.snapshot(self.image,self.before,self.tiles[:2],False)
        sample = success.verify(attempt,self.current,self.after,attempt[0]+1)
        self.assertEqual(sample[0]['source'],'数字キー')
        self.assertTrue(sample[0]['faces'][0]['stock'])
