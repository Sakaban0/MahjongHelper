from itertools import combinations
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest
import numpy as np

from mahjong_helper import autoplay, planner
from mahjong_helper.core import Settings, Result, Tile
from tests.test_strategy import simulate


class PlayTests(unittest.TestCase):
    def setUp(self):
        self.s = Settings(auto_stock=True, stock_regions=[[0,.8,1,.2]], stock_capacity=4,
                          auto_recover=True, deeper_strategy=True)
        self.image = np.full((240,300,3),235,np.uint8)
        self.auto = autoplay.AutoPlay()

    def stock_board(self):
        return simulate(['東西南北','中西白發'], [], stock_regions=self.s.stock_regions,
                        stock_capacity=4,auto_stock=True)

    def test_three_stock_moves_recheck_each_step(self):
        b = simulate(['東南西東北中發'], [], stock_regions=self.s.stock_regions,
                     stock_capacity=4,auto_stock=True)
        self.assertEqual(b.advice['move'],[1,2,3])
        for i in range(3):
            tile = autoplay.stock_target(b,self.s,self.auto.moved)
            self.assertEqual(tile.index,i+1)
            self.auto.sent_stock(b,tile)
            tile.visual['stock'] = True
            tile.rect = (i*60,200,50,35)
            b.tiles[i+1].state = '取れる'
            self.assertTrue(self.auto.verify_stock(b))
            if i<2:
                planner.apply_plan(b,self.s,planner.search(b,self.s))
        b.pairs = [(1,4)]
        self.assertIsNone(autoplay.stock_target(b,self.s,self.auto.moved))

    def test_four_way(self):
        choices = list(combinations((1,4,7,8),2))
        r = simulate(['東西南','東西北','東','東'],choices[::-1],
                     deeper_strategy=True,disjoint_pairs=True)
        self.assertEqual(len(r.strategy),6)
        self.assertEqual(r.pairs,[(1,4),(7,8)])
        self.assertEqual(r.strategy[(1,4)][2],2)
        self.assertTrue(set(r.pairs).issubset(choices))

    def test_trap_after_reply_and_finish(self):
        r = simulate(['東東','南南','西北'],[(1,2),(3,4)],deeper_strategy=True)
        self.assertEqual(r.danger_pairs,{(1,2),(3,4)})
        r = simulate(['東東','南南'],[(1,2),(3,4)],deeper_strategy=True)
        self.assertFalse(r.danger_pairs)

    def test_first_only(self):
        board = self.stock_board()
        tile = autoplay.stock_target(board,self.s)
        self.assertEqual(tile.index,1)
        self.auto.sent_stock(board,tile)
        self.assertFalse(self.auto.verify_stock(board))
        self.assertTrue(self.auto.halted)
        self.assertIsNone(autoplay.stock_target(board,self.s,1))
        self.s.stock_capacity=1
        self.assertIsNone(autoplay.stock_target(board,self.s))
        self.s.stock_capacity=4
        self.s.auto_stock=False
        self.assertIsNone(autoplay.stock_target(board,self.s))

    def test_verify_requires_matching_stock(self):
        board = self.stock_board()
        tile = board.tiles.pop(0)
        self.auto.sent_stock(board,tile)
        held = Tile(90,(10,200,50,35),'東',visual={'stock':True})
        board.tiles.append(held)
        self.assertTrue(self.auto.verify_stock(board))
        board.tiles.pop()
        self.auto.sent_stock(board,tile)
        held.pattern='中'
        board.tiles.append(held)
        self.assertFalse(self.auto.verify_stock(board))

    def test_exclude_failed_and_choose_alternative(self):
        r = simulate(['東東','南南'],[(1,2),(3,4)])
        self.auto.sent_pair(self.image,r.tiles[:2])
        self.assertEqual(self.auto.recover(self.image,r,self.s),1)
        self.assertEqual(r.pairs,[(3,4)])
        r.pairs=r.candidate_pairs=[(1,2),(3,4)]
        self.assertEqual(self.auto.recover(self.image,r,self.s),0)
        self.assertEqual(r.pairs,[(3,4)])
        r.tiles=r.tiles[:2]
        r.pairs=r.candidate_pairs=[(1,2)]
        self.auto.recover(self.image,r,self.s)
        self.assertEqual(r.pairs,[(1,2)])

    def test_changed_face_not_failed(self):
        r = simulate(['東東'],[(1,2)])
        self.auto.sent_pair(self.image,r.tiles)
        self.image[:78,:58]=0
        self.assertEqual(self.auto.recover(self.image,r,self.s),0)
        self.assertEqual(r.pairs,[(1,2)])

    def test_second_move_replanned_after_first(self):
        b=self.stock_board()
        first=autoplay.stock_target(b,self.s)
        self.auto.sent_stock(b,first)
        first.rect=(10,200,50,35)
        first.visual['stock']=True
        b.tiles[1].state='取れる'
        self.assertTrue(self.auto.verify_stock(b))
        planner.apply_plan(b,self.s,planner.search(b,self.s))
        second=autoplay.stock_target(b,self.s,self.auto.moved)
        self.assertEqual(second.index,5)
        b.pairs=[(2,6)]
        self.assertIsNone(autoplay.stock_target(b,self.s,self.auto.moved))

    def test_moving_board_and_ignored_animation(self):
        b=self.stock_board()
        changed=self.image.copy()
        changed[0:15,220:240]=0
        self.assertFalse(autoplay.unchanged(self.image,changed,b.tiles[0],self.s))
        self.s.ignored_regions=[[.7,0,.2,.1]]
        self.assertTrue(autoplay.unchanged(self.image,changed,b.tiles[0],self.s))
        b.plan_info['timed_out']=True
        self.assertIsNone(autoplay.stock_target(b,self.s))

    def test_click_one_then_wait(self):
        from mahjong_helper.ui import MainWindow
        b = self.stock_board()
        frame=SimpleNamespace(client_size=(300,240),image=self.image,screen_rect=(40,30,300,240))
        w=Mock(running=True,source='live',zero_held=True,busy=False,validated_frame=True,
               pending_pair_click=False,batch_slots=[],result=b,frame=frame,hwnd=1,
               last_debug=(self.image,b),generation=1,autoplay=self.auto,settings=self.s)
        w.overlay.result=b
        w.attempts.pending=None
        w.provider.capture.return_value=frame
        w.overlay.winId.return_value=42
        with patch('mahjong_helper.ui.active',return_value=True), patch(
                'mahjong_helper.capture.pressed_pair_numbers',return_value={0}) as keys, patch(
                'mahjong_helper.capture.click_pair',return_value=True) as click:
            changed = self.image.copy()
            changed[:30,:30] = 0
            w.provider.capture.return_value = SimpleNamespace(client_size=frame.client_size,image=changed)
            MainWindow.send_stock_tile(w)
            click.assert_not_called()
            self.assertFalse(w.autoplay.halted)
            self.assertFalse(w.validated_frame)
            w.provider.capture.return_value = frame
            w.result = w.overlay.result = b
            w.validated_frame = True
            MainWindow.send_stock_tile(w)
            MainWindow.send_stock_tile(w)
            click.assert_called_once_with(1,[(69,69)],42)
            self.assertIsNotNone(w.autoplay.ticket)
            self.assertFalse(w.validated_frame)
