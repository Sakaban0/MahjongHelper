import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox, QPushButton
from mahjong_helper.session import Session, batch_interval
from mahjong_helper.core import Settings, Result, Tile
from mahjong_helper.ui import MainWindow
from tests.test_strategy import simulate
from tools.make_demo import make


class StageTwo(unittest.TestCase):
    def test_calibration_reset(self):
        from mahjong_helper.core import Recognizer, read_image
        demo = Path(__file__).parents[1]/'examples/demo'
        settings = Settings.load(demo/'settings.json')
        settings.lock_method = settings.speed_details = settings.auto_pairs = True
        settings.flat_board = False
        reader = Recognizer(settings,demo)
        image = read_image(demo/'board_0.png')
        first = reader.analyze(image)
        again = reader.analyze(image)
        self.assertFalse(first.performance['method_reused'])
        self.assertTrue(again.performance['method_reused'])
        self.assertEqual(first.pairs,again.pairs)
        resized = reader.analyze(image[:-5])
        self.assertFalse(resized.performance['method_reused'])

    def test_audio(self):
        for key in ('start','stop','pair','failure'):
            with wave.open(str(Path(__file__).parents[1]/'mahjong_helper'/(key+'.wav'))) as wav:
                self.assertEqual(wav.getframerate(),44100)
                self.assertGreater(wav.getnframes(),1000)
                self.assertTrue(any(wav.readframes(500)))
        with self.assertRaises(ValueError):
            Settings(sound_volume=101).validate()

    def test_session(self):
        s = Session()
        tiles = [Tile(1,(0,0,50,60),'東'),Tile(2,(50,0,50,60),'東')]
        board = Result(tiles,[(1,2)])
        s.submit(True,tiles,board)
        self.assertEqual(s.disappeared,0)
        s.observe(4,None,Result([],[]))
        self.assertEqual(s.disappeared,1)
        s.submit(False,tiles,board)
        s.observe(6,True,board)
        self.assertEqual(s.failed,1)
        self.assertIn('5.0 ms',s.summary())

    def test_adaptive(self):
        s = Settings(batch_pair_interval=.5)
        board = Result([],[])
        queue = [((),None,board)]
        self.assertEqual(batch_interval(s,queue,0,2,board),.5)
        s.adaptive_batch = True
        self.assertEqual(batch_interval(s,queue,0,2,board),.25)
        self.assertEqual(batch_interval(s,queue,0,2,None),.5)
        self.assertGreater(batch_interval(s,queue,3,2,board),.5)
        board.reserved_move = True
        self.assertEqual(batch_interval(s,queue,0,2,board),.5)

    def test_follow_up(self):
        r = simulate(['東西南南西北'],[],stock_regions=[(0,0,.2,.1)],deeper_strategy=True)
        self.assertEqual(set(r.advice['pair']),{2,5})
        self.assertEqual(set(r.advice['next_pair']),{3,4})
        self.assertFalse(r.pairs)
        r = simulate(['東南南東'],[(1,4)],deeper_strategy=True)
        self.assertEqual(r.next_choices[(1,4)],1)

    def test_profile(self):
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as temp:
            base = make(temp)
            w = MainWindow(base/'settings.json')
            w.settings.sound_volume = 14
            def perform():
                dialog = app.activeModalWidget()
                buttons = {b.text(): b for b in dialog.findChildren(QPushButton)}
                buttons['現在の設定を新規保存'].click()
                w.settings.sound_volume = 88
                buttons['選択した設定に切り替える'].click()
                if dialog.isVisible():
                    dialog.reject()
            with patch.object(QInputDialog,'getText',return_value=('テスト',True)), patch.object(
                    QMessageBox,'question',return_value=QMessageBox.StandardButton.Yes):
                QTimer.singleShot(0,perform)
                w.edit_settings()
            self.assertEqual(w.settings.sound_volume,14)
            self.assertIsNone(w.hwnd)
            w.close()
            app.processEvents()
