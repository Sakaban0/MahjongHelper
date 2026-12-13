import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock,patch
import numpy as np
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6.QtWidgets import QApplication
from mahjong_helper import stall,core,autoplay,ui


class StallTests(TestCase):
    def setUp(self):
        self.monitor = stall.Monitor()
        self.settings = core.Settings(debug_mode=True,check_failure=False,batch_pair_interval=.1)
        self.board = core.Result([core.Tile(1,(5,5,30,40),'四筒',state='取れる'),
                                  core.Tile(2,(40,5,30,40),'四筒',state='取れない',reason='左右閉塞')],[])
        self.w = NS(settings=self.settings,source='live',hwnd=10,running=True,zero_held=True,
                    attempts=NS(pending=None),autoplay=autoplay.AutoPlay(),batch_slots=[],
                    pending_pair_click=False,planning_board=None,validated_frame=True,
                    busy=False,selecting_region=None,batch_started=1.,result=self.board,
                    stall_label=Mock(),save_stall=Mock(),refresh_stalled_board=Mock(),
                    image=np.full((60,90,3),200,np.uint8),draft_pool=NS(activeThreadCount=lambda:0),
                    key_snapshot=None)

    @patch('mahjong_helper.stall.destination',return_value={'pid':5})
    def test_focus_edges(self,_):
        event=self.monitor.focus_event
        self.assertIsNone(event(1,True,1))
        self.assertEqual(event(1,False,2)['pid'],5)
        self.assertIsNone(event(1,False,3))
        self.assertEqual(event(1,True,3.5)['elapsed_ms'],1500)
        self.assertIsNone(event(2,False,4))

    @patch('mahjong_helper.capture.active',return_value=True)
    @patch('mahjong_helper.capture.pressed_pair_numbers',return_value={0})
    @patch('mahjong_helper.stall.time.monotonic')
    def test_once_and_reset(self,clock,*_):
        for t in [1,2,3,4,10]:
            clock.return_value=t
            self.monitor.poll(self.w)
        self.w.save_stall.assert_called_once()
        self.w.refresh_stalled_board.assert_called_once()
        self.w.batch_started=11.
        self.settings.debug_mode=False
        for t in [11,13]:
            clock.return_value=t
            self.monitor.poll(self.w)
        self.w.save_stall.assert_called_once()
        self.assertEqual(self.w.refresh_stalled_board.call_count,2)
        self.w.batch_started=14.
        self.w.autoplay.halted=True
        for t in [14,17]:
            clock.return_value=t
            self.monitor.poll(self.w)
        self.assertEqual(self.w.refresh_stalled_board.call_count,2)

    def test_exclusions(self):
        self.assertIn('左右閉塞',stall.exclusions(self.board,self.settings)[0]['reason'])
        self.board.tiles[1].state='取れる'
        self.board.raw_pairs=[(1,2)]
        self.settings.stock_regions=[[0,0,1,.2]]
        self.settings.stock_capacity=1
        self.assertIn('空き不足',stall.exclusions(self.board,self.settings)[0]['reason'])

    def test_snapshot(self):
        app=QApplication.instance() or QApplication([])
        with TemporaryDirectory() as d:
            w=self.w
            w.debug_directory=lambda:Path(d)
            w.last_debug=(w.image,w.result,w.settings)
            w.timeline_pool=NS(start=lambda job:job.run())
            w.stall_saved=Mock()
            w.stall_error=Mock()
            ui.MainWindow.save_stall(w,'検証',2.,'開始')
            app.processEvents()
            folder=next((Path(d)/'stalls').iterdir())
            self.assertEqual({p.name for p in folder.iterdir()},{'board.png','annotated.png','result.json'})
            data=json.loads((folder/'result.json').read_text(encoding='utf8'))
            self.assertEqual(data['stall']['exclusions'][0]['pair'],[1,2])
