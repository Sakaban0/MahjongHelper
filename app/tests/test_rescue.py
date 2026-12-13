import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from mahjong_helper import core,stall


class RescueTests(TestCase):
    def setUp(self):
        self.settings = core.Settings()
        self.image = np.full((80,120,3),230,np.uint8)
        for i in (0,60):
            for y in (20,50):
                for x in (10,40):
                    self.image[y:y+10,i+x:i+x+10] = (25,30,120)
        self.tile = core.Tile(1,(0,0,60,80),auto_access='free',auto_reason='端')
        self.stock = core.Tile(2,(60,0,60,80),'四筒',visual={'stock':True})
        self.board = core.Result([self.tile,self.stock],[])

    def test_stock_and_blocked(self):
        self.tile.auto_access='unknown'
        self.assertFalse(core.rescue_unknown(self.image,self.board,self.settings,[]))
        self.tile.auto_access='free'
        self.assertTrue(core.rescue_unknown(self.image,self.board,self.settings,[]))
        core.evaluate(self.board,self.settings)
        self.assertEqual(self.tile.pattern,'四筒')
        self.assertEqual(len(self.board.pairs),1)

    def test_rivals_and_circle_guard(self):
        self.board.tiles.append(core.Tile(3,self.stock.rect,'別柄',visual={'stock':True}))
        self.assertFalse(core.rescue_unknown(self.image,self.board,self.settings,[]))
        self.board.tiles.pop()
        with patch('mahjong_helper.jade.circle_count',return_value=None):
            for self.stock.pattern in ('五筒','六筒'):
                self.assertFalse(core.rescue_unknown(self.image,self.board,self.settings,[]))

    def test_template_only(self):
        self.board.tiles.pop()
        with patch('mahjong_helper.core.precise_sample',return_value=core.ink_signature(self.image[:,:60])):
            samples=[('四筒',(),None)]
            self.assertFalse(core.rescue_unknown(self.image,self.board,self.settings,samples+[('別柄',(),None)]))
            self.assertTrue(core.rescue_unknown(self.image,self.board,self.settings,samples))
            self.assertEqual(self.tile.visual['rescue']['method'],'終盤精密照合')

    def test_duplicate_and_compare(self):
        m = stall.Monitor()
        self.assertFalse(m.duplicate(self.image,self.settings,1))
        self.assertTrue(m.duplicate(self.image.copy(),self.settings,7))
        self.assertFalse(m.duplicate(self.image,self.settings,62))
        before = self.board.to_dict()
        self.tile.pattern='四筒'
        diff=stall.comparison(before,self.board)
        self.assertEqual(diff['changed'][0]['fields']['pattern'],[None,'四筒'])

    def test_save_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            from unittest.mock import Mock
            root = Path(d)
            prior = self.board.to_dict()
            current = self.image.copy()
            current[0,0] = 0
            with patch('mahjong_helper.core.Recognizer') as reader:
                reader.return_value.analyze.return_value=self.board
                folder=stall.save(root,self.image,Mock(),prior,
                                  (current,(self.image,prior),self.settings,root))
                reader.return_value.analyze.assert_called_once_with(current)
            report=json.loads((folder/'comparison.json').read_text(encoding='utf8'))
            self.assertFalse(report['identical_pixels'])
            self.assertTrue((folder/'before.json').exists() and (folder/'after.json').exists())
