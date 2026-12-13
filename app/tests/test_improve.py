import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from mahjong_helper import improve, scoring
from mahjong_helper.core import Result,Settings,Tile,write_image


class ImprovementTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = np.zeros((120,240,3),np.uint8)
        self.tiles = [Tile(i,(x,5,40,60),'東',state='取れる') for i,x in enumerate((0,35,80),1)]
        self.result = Result(self.tiles,[(1,2)])

    def test_collection_unlabelled_duplicate_and_limit(self):
        self.assertFalse(improve.reasons(None,self.result,False))
        self.assertTrue(improve.reasons(None,self.result,True))
        data = self.result.to_dict()
        improve.collect(self.root,self.image,data,1)
        self.assertIn('類似',improve.collect(self.root,self.image+0,data,1))
        self.assertFalse(scoring.records(self.root))
        self.assertEqual(len(list(self.root.glob('review/case-*'))),1)
        noise = np.random.default_rng(11).integers(0,256,(900,900,3),dtype=np.uint8)
        self.assertIn('上限',improve.collect(self.root,noise,data,1))
        self.assertEqual(len(list(self.root.glob('review/case-*'))),1)

    def test_groups(self):
        data = self.result.to_dict()['tiles']
        data[0]['user_expected_layer'] = 3
        data[0]['user_expected_pattern'] = '南'
        info = improve.classify(data)
        self.assertEqual([info[i]['横位置'] for i in (1,2,3)],['左端','中央','右端'])
        self.assertEqual(info[1]['段数'],'3段')
        self.assertEqual(info[1]['柄'],'南')
        self.assertEqual(info[1]['枠の重なり'],'5〜30%未満')
        row = dict(context=info[1],correct=False,expected='取れない',actual='取れる')
        self.assertTrue(all(g[2:]==(1,1,1,0) for g in improve.weaknesses(dict(boards=[dict(rows=[row])]))))

    def test_tuning_uses_overrides_without_saving_or_mutating(self):
        data = self.result.to_dict()
        data['tiles'][0]['user_expected']='取れる'
        data['recognition_settings']={'threshold':.1,'tile_width':40}
        (self.root/'result1.json').write_text(json.dumps(data))
        write_image(self.root/'board1.png',self.image)
        s=Settings(threshold=.8)
        def build(opts,base):
            self.assertEqual(opts.tile_width,40)
            self.assertGreater(opts.threshold,.1)
            class Reader:
                def analyze(reader,image):
                    self.tiles[0].state = '取れる' if opts.threshold>.8 else '取れない'
                    return self.result
            return Reader()
        with patch.object(scoring,'Recognizer',side_effect=build):
            outcome = improve.tune(self.root,self.root,s,lambda x:None,lambda:False)
            self.assertEqual(len(outcome['trials']),7)
            self.assertEqual(outcome['trials'][outcome['best']]['params']['threshold'],.835)
            self.assertIsNone(improve.tune(self.root,self.root,s,lambda x:None,lambda:True))
        self.assertEqual(s.threshold,.8)
        self.assertFalse((self.root/'scores').exists())

    def test_new_unsafe_result_never_recommended(self):
        def run(*args,**kwargs):
            changed = bool(kwargs['benchmark'])
            rows = [dict(expected='取れない',previous='取れない',actual='取れる' if changed else '取れない',
                         correct=not changed,practical_correct=not changed)]
            rows.extend([dict(expected='取れる',previous='判定不明',actual='取れる' if changed else '判定不明',
                              correct=changed,practical_correct=changed)]*2)
            return dict(boards=[dict(rows=rows,elapsed_ms=10)],errors=[])
        with patch.object(scoring,'replay',side_effect=run):
            result=improve.tune(self.root,self.root,Settings(),lambda x:None,lambda:False)
            self.assertEqual(result['best'],0)

    def test_exclude_invalid_record(self):
        folder = self.root/'9'
        folder.mkdir()
        for name in ['result1.json','result2.json']:
            (folder/name).touch()
        self.assertEqual(scoring.records(self.root),[folder/'result2.json'])
