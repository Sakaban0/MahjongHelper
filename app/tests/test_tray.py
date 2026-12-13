import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from mahjong_helper import autoplay
from mahjong_helper.core import Settings, Result, Tile, prioritize_pairs
from mahjong_helper.ui import MainWindow


def board(names,stock):
    tiles = [Tile(i+1,(i*40,100 if i in stock else 0,36,44),name,
                  state='取れる',visual={'stock':i in stock}) for i,name in enumerate(names)]
    return Result(tiles,[(a.index,b.index) for a in tiles for b in tiles
                         if a.index<b.index and a.pattern==b.pattern])


class TrayTests(unittest.TestCase):
    def setUp(self):
        self.s=Settings(stock_regions=[[0,.5,1,.5]],stock_capacity=3,pair_click_interval=.01)
        self.image=np.full((200,300,3),220,np.uint8)

    def test_one_slot_filters_and_full_stops(self):
        r=board('東南東西西',{0,1})
        prioritize_pairs(r,self.s)
        self.assertEqual(r.pairs,[(1,3)])
        self.s.stock_capacity=2
        prioritize_pairs(r,self.s)
        self.assertFalse(r.pairs)

    def test_same_pattern_first_click_consumes_held(self):
        r=board('東東東',{0})
        prioritize_pairs(r,self.s)
        self.assertTrue(r.pairs)
        self.assertTrue(all(1 in p for p in r.pairs))

    def test_held_only(self):
        r=board('東東',{0,1})
        prioritize_pairs(r,self.s)
        self.assertFalse(r.pairs)
        self.assertFalse(autoplay.click_targets(r,(1,2),self.s,self.image.shape))

    def test_clear_and_reorder(self):
        r=board('東南東',{0,1})
        for explicit in [False,True]:
            auto=autoplay.AutoPlay()
            auto.sent_stock(r,r.tiles[2],r.tiles[0] if explicit else None)
            self.assertTrue(auto.verify_stock(board('南',{0})))
            self.assertTrue(auto.cleared)
            self.assertFalse(auto.halted)
            auto.sent_stock(r,r.tiles[2],r.tiles[0])
            self.assertFalse(auto.verify_stock(board('東',{0})))
            self.assertFalse(auto.cleared)

    def test_click_paths(self):
        for names,stock,auto,centers in [
            ('東東',{0},True,[(68,52)]),('東東',{1},False,[(28,52)]),
            ('東東',{0,1},True,[]),('東東',set(),False,[(28,52),(68,52)])]:
            r=board(names,stock)
            self.s.pair_click_interval=.01 if stock else 0
            self.s.auto_pair_trace=False
            frame=SimpleNamespace(image=self.image,screen_rect=(10,30,300,200),client_size=(300,200))
            w=Mock(generation=0,settings=self.s,frame=frame,autoplay=autoplay.AutoPlay(),running=True,
                   pending_pair_click=False,hwnd=1,zero_held=False,reservation=None)
            w.attempts.pending=None
            w.provider.capture.return_value=frame
            w.overlay.winId.return_value=2
            w.recording.return_value=False
            with patch('mahjong_helper.ui.active',return_value=True),patch(
                    'mahjong_helper.capture.click_pair',return_value=True) as click,patch(
                    'mahjong_helper.ui.QTimer.singleShot') as timer:
                MainWindow.click_snapshot_pair(w,self.image,r,{0:(1,2)},(1,2),auto)
                timer.assert_not_called()
                if centers:
                    click.assert_called_once_with(1,centers,2)
                else:
                    click.assert_not_called()

    def test_small_dim_tray_change_is_not_a_new_tile(self):
        self.s.tile_width,self.s.tile_height=85,107
        after=self.image.copy()
        after[110:116,5:12]-=21
        self.assertTrue(autoplay.stock_unchanged(self.image,after,self.s))
        after[110:150,5:45]-=20
        self.assertFalse(autoplay.stock_unchanged(self.image,after,self.s))

    def test_animation_preserves_queue_until_tray_settles(self):
        r=board('東東西西',set())
        entries=[((),self.image,r,{},pair) for pair in r.pairs]
        w=Mock(batch_slots=entries.copy(),tray_retry=None,validated_frame=True)
        w.click_snapshot_pair.side_effect=[autoplay.RETRY_TRAY,True,True]
        with patch('mahjong_helper.capture.pressed_pair_numbers',return_value={0}):
            MainWindow.run_pair_batch(w)
            self.assertIs(w.batch_slots[0],entries[0])
            MainWindow.run_pair_batch(w)
            self.assertIs(w.batch_slots[0],entries[1])
            MainWindow.run_pair_batch(w)
        self.assertEqual([c.args[3] for c in w.click_snapshot_pair.call_args_list],
                         [(1,2),(1,2),(3,4)])
        self.assertEqual(w.batch_slots,[])
        w.gate.reset.assert_not_called()

    def test_persistent_tray_change_requests_rescan(self):
        r=board('東東',set())
        w=Mock(batch_slots=[((),self.image,r,{},(1,2))],tray_retry=None,validated_frame=True)
        w.click_snapshot_pair.return_value=autoplay.RETRY_TRAY
        with patch('mahjong_helper.capture.pressed_pair_numbers',return_value={0}),patch(
                'mahjong_helper.ui.time.monotonic',side_effect=[1.,2.]):
            MainWindow.run_pair_batch(w)
            MainWindow.run_pair_batch(w)
        self.assertIsNone(w.batch_slots)
        self.assertFalse(w.validated_frame)
        w.gate.reset.assert_called_once()

    def test_unconfigured_and_stale(self):
        r=board('東東',{0})
        self.assertEqual(autoplay.click_targets(r,(1,2),Settings(),self.image.shape),(1,2))
        after=self.image.copy()
        after[110:130,5:20]=0
        self.assertFalse(autoplay.stock_unchanged(self.image,after,self.s))
        r.tiles[0].visual.clear()
        self.assertFalse(autoplay.click_targets(r,(1,2),self.s,self.image.shape))
