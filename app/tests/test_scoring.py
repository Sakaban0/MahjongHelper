import unittest
from mahjong_helper.core import Tile
from mahjong_helper.scoring import grade, compare


class ScoringTests(unittest.TestCase):
    def test_moved_number_and_separate_layer_score(self):
        old = dict(index=10, rect=[10, 20, 50, 70], user_expected='取れる', user_expected_layer=3)
        tile = Tile(2, (12, 22, 50, 70), state='取れる', visual={'estimated_layer': 1})
        rows = grade([old], [tile])
        self.assertEqual([r['correct'] for r in rows], [True, False])
        self.assertEqual(rows[1]['actual'], '2段')
        self.assertEqual(rows[0]['detected_index'], 2)
        board = dict(image='board1.png', hash='same', rows=rows)
        tile.state = '判定不明'
        tile.visual['estimated_layer'] = 2
        updated = dict(board, rows=grade([old], [tile]))
        compare({'boards':[updated]}, {'boards':[board]})
        self.assertEqual([r['change'] for r in updated['rows']], ['悪化','改善'])

    def test_removed_false_detection_and_missing_real_tile(self):
        old = dict(index=1, rect=[0, 0, 40, 50], user_expected='検出がおかしい')
        real = dict(index=2, rect=[40, 0, 40, 50], user_expected='取れない')
        self.assertEqual([r['correct'] for r in grade([old, real], [])], [True, False])
        self.assertFalse(grade([real], [Tile(1, real['rect'])])[0]['correct'])
        self.assertFalse(grade([old], [Tile(3, old['rect'])])[0]['correct'])
        self.assertEqual(grade([dict(index=1, rect=old['rect'])], []), [])

    def test_time_comparison_only_uses_identical_boards(self):
        from mahjong_helper.scoring import summary
        def board(digest, ms):
            return dict(image='board1.png', hash=digest, rows=[], elapsed_ms=ms, saved_settings=True)
        report = dict(boards=[board('same', 50), board('new', 600)], errors=[], skipped=[])
        compare(report, dict(boards=[board('same', 100), board('old', 700)]))
        self.assertEqual(report['boards'][0]['delta_ms'], -50)
        self.assertNotIn('delta_ms', report['boards'][1])
        self.assertIn('-50.0%', summary(report))

    def test_practical_and_strict_scores(self):
        from mahjong_helper.scoring import enrich
        rows = []
        for expected, actual in [('取れない','判定不明'), ('取れない','取れる'),
                                 ('取れない','未検出'), ('取れる','判定不明'),
                                 ('取れる','取れる'), ('段数','判定不明')]:
            rows.append(dict(metric=expected, expected=expected, actual=actual, correct=expected==actual))
        rows[0]['previous'] = '取れる'
        report = enrich(dict(boards=[dict(rows=rows)]))
        self.assertEqual(rows[0]['practical_change'], '改善')
        self.assertFalse(rows[2]['practical_correct'])
        stats = report['access_stats']
        self.assertEqual(stats['実用精度']['rate'], 2/5)
        self.assertEqual(stats['厳密精度']['rate'], 1/5)
        self.assertEqual(stats['誤取得率']['rate'], 1/3)
        self.assertEqual(stats['取り逃し率']['rate'], 1/2)
        self.assertEqual(stats['判定保留率']['rate'], 2/5)
        self.assertIsNone(enrich(dict(boards=[]))['access_stats']['誤取得率']['rate'])

    def test_missing_and_pattern(self):
        box=dict(index=-1,rect=[50,0,40,50],user_missing=True,user_expected_pattern='六筒')
        tile=Tile(4,(50,0,40,50),'五筒')
        self.assertEqual([r['correct'] for r in grade([box],[])],[False,False])
        self.assertEqual([r['correct'] for r in grade([box],[tile])],[True,False])
        tile.pattern='六筒'
        self.assertTrue(all(r['correct'] for r in grade([box],[tile])))
        old=dict(index=1,rect=[51,0,40,50])
        self.assertFalse(any(r['correct'] for r in grade([old,box],[tile])))
