import copy
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from mahjong_helper.core import (Tile, Result, Settings, Recognizer, StabilityGate,
    evaluate, project, read_image, suppress, infer_size)
from tools.make_demo import make, face


def tile(i, x, y, z=0, pattern='circle'):
    return Tile(i, (x*60, y*80, 60, 80), pattern, 1., board_x=x, board_y=y, level=z)


class RulesTests(unittest.TestCase):
    def test_ignored_gauge_does_not_restart_stability(self):
        settings = Settings(stable_frames=2, ignored_regions=[[.6, 0, .4, .2]])
        gate = StabilityGate(settings)
        frame = np.zeros((251, 401, 3), np.uint8)
        self.assertEqual(gate.push(frame), 'moving')
        for tick in range(1, 6):
            frame[:50, 241:241+tick*20] = 240
            self.assertEqual(gate.push(frame), 'ready' if tick == 1 else 'unchanged')
        frame[110:160, 40:85] = 220
        self.assertEqual(gate.push(frame), 'moving')
        self.assertEqual(gate.push(frame), 'ready')


    def test_exclusion_and_stock_on_demo_image(self):
        demo = Path(__file__).resolve().parents[1] / 'examples/demo'
        settings = Settings.load(demo / 'settings.json')
        image = read_image(demo / 'board_0.png')
        h, w = image.shape[:2]
        first, second = json.loads((demo / 'truth.json').read_text())[0][:2]
        def region(item):
            x,y,rw,rh = item['rect']
            return [x/w,y/h,rw/w,rh/h]
        settings.stock_regions = [region(first), region(second)]
        settings.ignored_regions = [region(second)]
        result = Recognizer(settings, demo).analyze(image)
        held = [t for t in result.tiles if t.visual.get('stock')]
        self.assertEqual(len(result.tiles), 11)
        self.assertEqual(len(held), 1)
        self.assertEqual(held[0].state, '取れる')
        self.assertIn(held[0].index, result.pairs[0])


    def test_cache_reuse_and_empty_stock(self):
        from mahjong_helper.core import RecognitionCache
        demo = Path(__file__).resolve().parents[1] / 'examples/demo'
        settings = Settings.load(demo/'settings.json')
        settings.speed_details = True
        image = read_image(demo/'board_0.png')
        h, w = image.shape[:2]
        x, y, tw, th = json.loads((demo/'truth.json').read_text())[0][0]['rect']
        settings.stock_regions = [[x/w, y/h, tw/w, th/h]]
        cache = RecognitionCache()
        first = Recognizer(settings, demo, cache).analyze(image)
        second = Recognizer(settings, demo, cache).analyze(image)
        self.assertEqual(first.tiles, second.tiles)
        self.assertGreater(second.performance['cache_hits'], 0)
        self.assertEqual(second.performance['stock_mode'], '再利用')
        image[y:y+th, x:x+tw] = 0
        empty = Recognizer(settings, demo, cache).analyze(image)
        self.assertEqual(empty.performance['stock_mode'], '空')
        self.assertFalse(any(t.visual.get('stock') for t in empty.tiles))
        settings.templates = []
        reader = Recognizer(settings, demo, cache)
        self.assertFalse(reader.cache.faces)

    def test_felt_speckles_at_left_edge_and_contiguous_blocker(self):
        from mahjong_helper.visual_access import exterior_clear
        mask = np.ones((100, 100), bool)
        rect = (45, 20, 45, 60)
        for y in (32, 54):
            mask[y, 27:30] = False
        self.assertTrue(exterior_clear(mask, rect, 'left')[0])
        mask[48:55, 27:30] = False
        self.assertFalse(exterior_clear(mask, rect, 'left')[0])

    def test_bundled_patterns_distinguish_seven_and_nine_bamboo_after_resize(self):
        folder = Path(__file__).resolve().parents[1]/'mahjong_helper'/'visible_refs'
        names = json.loads((folder/'tiles.json').read_text(encoding='utf8'))
        sheet = read_image(folder/'tiles.png')
        recognizer = Recognizer(Settings(auto_register=True), folder)
        for name in ('七索', '九索'):
            i = names.index(name)
            face = cv2.resize(sheet[i*88:(i+1)*88], (48,66), interpolation=cv2.INTER_AREA)
            self.assertEqual(recognizer.classify(face)[0], name)

    def test_blank_faces_pair_without_templates(self):
        board = np.full((140, 300, 3), (65, 95, 30), np.uint8)
        for x in (20, 120, 220):
            board[30:110, x:x+60] = (219, 221, 226)
        board[60:65, 245:250] = 60
        result = Recognizer(Settings(flat_board=True), Path('.')).analyze(board)
        self.assertEqual([t.pattern for t in result.tiles], ['白', '白', None])
        self.assertEqual(result.pairs, [(1, 2)])

    def judge(self, tiles, certified=True, groups=None):
        result = Result(tiles, [])
        evaluate(result, Settings(), groups, certified)
        return result

    def test_one_side_free(self):
        result = self.judge([tile(1, 0, 0), tile(2, 1, 0)])
        self.assertEqual(result.pairs, [(1, 2)])

    def test_both_sides_blocked(self):
        result = self.judge([tile(1, 0, 0), tile(2, 1, 0), tile(3, 2, 0)])
        self.assertEqual(result.tiles[1].state, '取れない')
        self.assertEqual(result.pairs, [(1, 3)])

    def test_half_row_blocker(self):
        result = self.judge([tile(1, 0, 0), tile(2, -1, .5), tile(3, 1, -.5)])
        self.assertEqual(result.tiles[0].state, '取れない')

    def test_above_blocks(self):
        result = self.judge([tile(1, 0, 0), tile(2, .5, .5, 1), tile(3, 3, 0)])
        self.assertEqual(result.tiles[0].above, [2])
        self.assertEqual(result.tiles[0].state, '取れない')
        self.assertNotIn(1, sum((list(p) for p in result.pairs), []))

    def test_unknown_level_withholds(self):
        result = self.judge([tile(1, 0, 0), tile(2, 3, 0, None), tile(3, 6, 0)])
        self.assertEqual(result.pairs, [])
        self.assertEqual(result.tiles[0].state, '判定不明')

    def test_unknown_pattern_is_still_blocker(self):
        result = self.judge([tile(1, 0, 0), tile(2, -1, 0, pattern=None), tile(3, 1, 0)])
        self.assertEqual(result.tiles[0].state, '取れない')
        self.assertEqual(result.pairs, [])

    def test_unverified_no_pairs(self):
        self.assertFalse(self.judge([tile(1, 0, 0), tile(2, 3, 0)], False).pairs)

    def test_manual_accessibility_needs_two_known_confirmed_tiles(self):
        a, b, c = tile(1, 0, 0, None), tile(2, 3, 0, None), tile(3, 6, 0, None)
        a.access_confirmed = True
        result = self.judge([a, b, c], False)
        self.assertFalse(result.pairs)
        b.access_confirmed = True
        evaluate(result, Settings(), certified=False)
        self.assertEqual(result.pairs, [(1, 2)])
        self.assertEqual(c.state, '判定不明')
        b.pattern = None
        evaluate(result, Settings(), certified=False)
        self.assertFalse(result.pairs)
        self.assertEqual(b.state, '判定不明')

    def test_pair_status_explains_withholding(self):
        from mahjong_helper.core import pair_status
        result = self.judge([tile(1, 0, 0), tile(2, 3, 0)], False)
        self.assertIn('取れるか未確認', pair_status(result))
        result.tiles[0].access_confirmed = True
        evaluate(result, Settings(), certified=False)
        self.assertIn('同グループの2枚がありません', pair_status(result))

    def test_same_level_conflict(self):
        result = self.judge([tile(1, 0, 0), tile(2, .5, 0)])
        self.assertEqual(result.pairs, [])
        self.assertTrue(all(t.state == '判定不明' for t in result.tiles))

    def test_groups_and_three_tiles(self):
        result = self.judge([tile(1, 0, 0, pattern='spring'), tile(2, 3, 0, pattern='summer'),
                             tile(3, 6, 0, pattern='spring')], groups={'spring':'season', 'summer':'season'})
        self.assertEqual(len(result.pairs), 3)

    def test_projection_removes_layer_offset(self):
        t = tile(1, 0, 0, 2)
        t.rect = (108, 148, 60, 80)
        project(t, Settings(layer_dx=-6, layer_dy=-6))
        self.assertEqual((t.board_x, t.board_y), (2, 2))

    def test_removal_recomputes(self):
        result = self.judge([tile(1, 0, 0), tile(2, 1, 0), tile(3, 2, 0)])
        result.tiles.pop(0)
        evaluate(result, Settings(), certified=True)
        self.assertEqual(result.pairs, [(2, 3)])

    def test_duplicate_suppression(self):
        self.assertEqual(len(suppress([(1, 1, 60, 80), (2, 2, 58, 78), (100, 1, 60, 80)])), 2)


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.directory = make(cls.temp.name)
        cls.settings = Settings.load(cls.directory/'settings.json')
        cls.recognizer = Recognizer(cls.settings, cls.directory)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_five_random_synthetic_boards(self):
        truth = json.loads((self.directory/'truth.json').read_text())
        counts, timings = [], []
        for seed in range(5):
            image = read_image(self.directory/f'board_{seed}.png')
            result = self.recognizer.analyze(image)
            expected = {tuple(t['rect']):t['pattern'] for t in truth[seed]}
            self.assertEqual(len(result.tiles), 12, seed)
            for detected in result.tiles:
                self.assertEqual(detected.pattern, expected[detected.rect])
            self.assertEqual(len(result.pairs), 18)
            timings.append(round(result.elapsed_ms, 2))
            counts.append(len(result.tiles))
        print('Synthetic 5 boards: detections=', counts, 'recognition ms=', timings)

    def test_ambiguous_examples(self):
        settings = copy.deepcopy(self.settings)
        settings.templates.append({'id':'identical_other_id', 'path':'templates/circle.png'})
        recognizer = Recognizer(settings, self.directory)
        self.assertIsNone(recognizer.classify(face('circle'))[0])

    def test_unknown_surface_retained(self):
        settings = copy.deepcopy(self.settings)
        settings.templates = []
        result = Recognizer(settings, self.directory).analyze(read_image(self.directory/'board_0.png'))
        self.assertEqual(len(result.tiles), 12)
        self.assertTrue(all(t.pattern is None for t in result.tiles))
        self.assertFalse(result.pairs)

    def test_overlap_is_not_claimed_free(self):
        settings = copy.deepcopy(self.settings)
        settings.flat_board = False
        result = Recognizer(settings, self.directory).analyze(read_image(self.directory/'overlap_ambiguous.png'))
        self.assertFalse(result.pairs)
        self.assertTrue(all(t.state == '判定不明' for t in result.tiles if t.rect[0] < 200))

    def test_size_estimation(self):
        self.assertEqual(infer_size(read_image(self.directory/'board_0.png')), (60, 80))

    def test_multiple_scales(self):
        for scale in (.75, 1.25):
            image = cv2.resize(read_image(self.directory/'board_0.png'), None, fx=scale, fy=scale)
            settings = copy.deepcopy(self.settings)
            settings.tile_width *= scale
            settings.tile_height *= scale
            result = Recognizer(settings, self.directory).analyze(image)
            self.assertEqual(len(result.tiles), 12)
            self.assertTrue(all(t.pattern is not None for t in result.tiles))

    def test_settings_round_trip(self):
        self.assertEqual(Settings.load(self.directory/'settings.json'), self.settings)


class StabilityTests(unittest.TestCase):
    def test_animation_returning_to_previous_board_rebuilds(self):
        gate = StabilityGate(Settings())
        a = np.zeros((300, 400, 3), np.uint8)
        for _ in range(3):
            gate.push(a)
        b = a.copy()
        b[40:120, 50:110] = 200
        self.assertEqual(gate.push(b), 'moving')
        self.assertEqual([gate.push(a) for _ in range(3)], ['moving', 'moving', 'ready'])

    def test_animation_and_removal_and_reset(self):
        gate = StabilityGate(Settings())
        a = np.zeros((300, 400, 3), np.uint8)
        self.assertEqual([gate.push(a) for _ in range(3)], ['moving', 'moving', 'ready'])
        self.assertEqual(gate.push(a), 'unchanged')
        b = a.copy()
        b[40:120, 50:110] = 240
        self.assertEqual(gate.push(b), 'moving')
        c = b.copy()
        c[40:120, 50:110] = 120
        self.assertEqual(gate.push(c), 'moving')
        self.assertEqual(gate.push(b), 'moving')
        self.assertEqual(gate.push(b), 'moving')
        self.assertEqual(gate.push(b), 'ready')
        gate.reset()
        self.assertEqual(gate.push(b), 'moving')


if __name__ == '__main__':
    unittest.main()
