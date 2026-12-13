import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import tempfile
from pathlib import Path
from unittest.mock import patch
from mahjong_helper.capture import Frame
import unittest

from PySide6.QtWidgets import QApplication, QDialog, QComboBox, QLineEdit
from PySide6.QtCore import QEventLoop, QTimer, Qt, QPoint
from PySide6.QtTest import QTest
from mahjong_helper.ui import MainWindow
from mahjong_helper.core import Recognizer, read_image
from tools.make_demo import make


class UiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = make(self.temp.name)
        self.window = MainWindow(self.directory/'settings.json')
        self.window.image = read_image(self.directory/'board_0.png')
        self.window.canvas.set_image(self.window.image)
        self.window.result = Recognizer(self.window.settings, self.directory).analyze(self.window.image)
        self.window.show_result()

    def tearDown(self):
        self.window.close()
        self.app.processEvents()
        self.temp.cleanup()

    def test_quick_debug_uses_current_frame_and_never_replaces_files(self):
        w = self.window
        self.assertTrue(w.quick_button.isHidden())
        parent = w.debug_directory()
        (parent / '3').mkdir(parents=True)
        latest = w.image.copy()
        latest[:8] = 37
        w.canvas.set_image(latest)
        w.quick_debug()
        folder = parent / '4'
        self.assertTrue((read_image(folder/'board1.png') == latest).all())
        self.assertFalse((read_image(folder/'annotated1.png') == latest).all())
        import json
        self.assertEqual(json.loads((folder/'result1.json').read_text(encoding='utf8')),
                         json.loads(json.dumps(w.canvas.result.to_dict())))
        (folder/'annotated2.png').write_bytes(b'existing')
        w.quick_debug()
        self.assertEqual((folder/'annotated2.png').read_bytes(), b'existing')
        self.assertFalse((folder/'board2.png').exists())
        self.assertTrue((folder/'board3.png').exists())
        self.assertTrue((folder/'annotated3.png').exists())

        (folder/'result4.json').write_bytes(b'existing')
        w.canvas.result = None
        w.quick_debug()
        self.assertEqual((folder/'result4.json').read_bytes(), b'existing')
        self.assertFalse((folder/'board4.png').exists())
        self.assertIsNone(json.loads((folder/'result5.json').read_text(encoding='utf8')))

    def test_review_menu_saves_the_marked_frame(self):
        import json
        from PySide6.QtGui import QContextMenuEvent
        from PySide6.QtWidgets import QMenu
        w = self.window
        canvas = w.canvas
        tile = w.result.tiles[0]
        x, y, width, height = tile.rect
        point = QPoint(round((x+width/2)*canvas.scale), round((y+height/2)*canvas.scale))
        event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point, canvas.mapToGlobal(point))
        def choose(label):
            class TestMenu(QMenu):
                def exec(self, pos):
                    actions = list(self.actions())
                    for action in self.actions():
                        if action.menu():
                            actions.extend(action.menu().actions())
                    return next((a for a in actions if a.text() == label), None)
            with patch('mahjong_helper.ui.ReviewMenu', TestMenu):
                canvas.contextMenuEvent(event)
        choose('取れる')
        self.assertFalse(canvas.review_marks)
        canvas.review_enabled = True
        choose('取れる')
        choose(None)
        self.assertEqual(canvas.review_marks, {tile.index: '取れる'})
        choose('3段目')
        choose('段数指定を取り消す')
        self.assertFalse(canvas.review_layers)
        self.assertIn(tile.index, canvas.review_marks)
        choose('この牌の指定をすべて取り消す')
        self.assertIsNone(canvas.review_snapshot)
        def press_digit():
            QTest.keyClick(QApplication.activePopupWidget(), Qt.Key.Key_2)
        QTimer.singleShot(0, press_digit)
        canvas.contextMenuEvent(event)
        self.assertIsNotNone(canvas.review_snapshot)
        self.assertFalse(canvas.review_marks)
        w.quick_debug()
        saved = json.loads((w.quick_folder/'result1.json').read_text(encoding='utf8'))
        recorded = next(t for t in saved['tiles'] if t['index'] == tile.index)
        self.assertEqual(recorded['user_expected_layer'], 2)
        self.assertNotIn('user_expected', recorded)
        choose('取れない')
        choose('3段目')
        choose('検出がおかしい')
        self.assertFalse(canvas.review_layers)
        canvas.result = None
        canvas.set_image(w.image * 0)
        w.quick_debug()
        folder = w.quick_folder
        self.assertTrue((read_image(folder/'board2.png') == w.image).all())
        tiles = json.loads((folder/'result2.json').read_text(encoding='utf8'))['tiles']
        marked = [t for t in tiles if 'user_expected' in t]
        self.assertEqual([(t['index'], t['state'], t['user_expected']) for t in marked],
                         [(tile.index, tile.state, '検出がおかしい')])
        self.assertIsNone(canvas.review_snapshot)

    def test_assist_settings_saved(self):
        from PySide6.QtWidgets import QCheckBox, QTabWidget
        from mahjong_helper.core import Settings
        w = self.window
        def configure():
            dialog = QApplication.activeModalWidget()
            tabs = dialog.findChild(QTabWidget)
            for i in range(tabs.count()):
                if tabs.tabText(i) == '認識補助':
                    for check in tabs.widget(i).findChildren(QCheckBox):
                        check.setChecked(True)
            dialog.accept()
        QTimer.singleShot(0,configure)
        w.edit_settings()
        saved = Settings.load(w.config_path)
        self.assertTrue(saved.check_failure and saved.differential and saved.board_history)
        self.assertTrue(saved.save_failure and saved.exclude_failure)
        self.assertEqual(saved.pair_ranks['gain'],0)

    def test_verification_holds_queue_and_excludes_failed_pair(self):
        import copy
        w = self.window
        w.source = 'live'
        w.settings.check_failure = True
        w.running = True
        w.hwnd = 1
        w.frame = object()
        w.validated_frame = True
        board = w.result
        w.overlay.result = board
        w.start_pair_batch()
        pair = board.pairs[0]
        w.finish_pair_click(w.image, board, {0:pair}, pair)
        self.assertIsNotNone(w.attempts.pending)
        w.number_keys_down = set()
        with patch('mahjong_helper.ui.active',return_value=True), patch(
                'mahjong_helper.capture.pressed_pair_numbers',return_value={0}), patch.object(
                w,'run_pair_batch') as dispatch:
            w.poll_pair_keys()
            dispatch.assert_not_called()
        w.frame = None
        w.running = False
        w.analyzed(w.generation,w.image,copy.deepcopy(board))
        self.assertIsNone(w.attempts.pending)
        self.assertNotIn(pair,w.result.pairs)
        self.assertNotIn(pair,[q[-1] for q in w.batch_slots])

    def test_planning_settings_and_async_result(self):
        from PySide6.QtWidgets import QTabWidget, QSpinBox
        from mahjong_helper.core import Settings
        from tests.test_planner import example
        w = self.window
        def configure():
            dialog=QApplication.activeModalWidget()
            tabs=dialog.findChild(QTabWidget)
            for i in range(tabs.count()):
                if tabs.tabText(i)=='先読み':
                    for spin in tabs.widget(i).findChildren(QSpinBox):
                        if spin.maximum()==8:
                            spin.setValue(3)
            dialog.accept()
        QTimer.singleShot(0,configure)
        w.edit_settings()
        self.assertEqual(Settings.load(w.config_path).search_depth,3)
        w.result=example()
        w.show_result()
        self.assertTrue(w.plan_pool.waitForDone(1000))
        self.app.processEvents()
        self.assertTrue(w.result.plan_info['clear'])
        self.assertEqual(w.result.pairs,[(3,4)])
        w.settings.debug_mode=True
        w.quick_debug()
        import json
        self.assertEqual(json.loads((w.quick_folder/'result1.json').read_text(encoding='utf8'))['lookahead']['route'],[[3,4],[1,2]])

    def test_quick_timeline_only_on_request(self):
        import json
        from mahjong_helper.scoring import records
        w=self.window
        w.settings.debug_mode=True
        w.settings.timeline_debug=True
        w.analyzed(w.generation,w.image,w.result)
        self.assertTrue(w.timeline.frames)
        self.assertFalse(w.debug_directory().exists())
        w.quick_debug()
        self.assertTrue(w.timeline_pool.waitForDone(3000))
        self.app.processEvents()
        dest=w.quick_folder/'timeline1'
        self.assertTrue((dest/'index.html').is_file())
        data=json.loads((dest/'timeline.json').read_text(encoding='utf8'))
        self.assertEqual(data['events'][-1]['event'],'クイックデバッグ')
        self.assertEqual(len(records(w.debug_directory())),1)
        w.quick_debug()
        w.timeline_pool.waitForDone()
        self.app.processEvents()
        self.assertTrue((w.quick_folder/'timeline2'/'timeline.json').exists())
        w.settings.timeline_debug=False
        w.quick_debug()
        self.assertFalse((w.quick_folder/'timeline3').exists())
        self.assertTrue((w.quick_folder/'result3.json').exists())

    def test_review_select_all_and_stroke(self):
        from mahjong_helper.core import Result, Tile
        w=self.window
        c=w.canvas
        w.show()
        w.activateWindow()
        self.app.processEvents()
        c.review_enabled=True
        c.result=Result([Tile(i,(x,30,40,50)) for i,x in enumerate([20,80,140],1)],[])
        c.zoom=.75
        c.set_image(w.image)
        def at(x,y):
            return QPoint(round(x*c.scale), round(y*c.scale))
        shift=Qt.KeyboardModifier.ShiftModifier
        left=Qt.MouseButton.LeftButton
        QTest.mouseMove(c,at(10,10))
        QTest.keyClick(c,Qt.Key.Key_A,Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(c.review_selection,{1,2,3})
        QTest.keyClick(c,Qt.Key.Key_Escape)
        QTest.mouseClick(c,left,shift,at(160,55))
        QTest.mousePress(c,left,shift,at(72,85))
        QTest.mouseMove(c,at(10,20))
        self.assertEqual(c.review_stroke,{1})
        QTest.mouseRelease(c,left,shift,at(10,20))
        self.assertEqual(c.review_selection,{1,3})
        QTest.mousePress(c,left,shift,at(10,20))
        QTest.mouseMove(c,at(180,85))
        QTest.keyClick(c,Qt.Key.Key_Escape)
        QTest.mouseRelease(c,left,shift,at(180,85))
        self.assertEqual(c.review_selection,{1,3})
        # A bent path around the middle tile must leave it untouched.
        QTest.mousePress(c,left,shift,at(40,55))
        QTest.mouseMove(c,at(40,10))
        QTest.mouseMove(c,at(160,10))
        QTest.mouseRelease(c,left,shift,at(160,55))
        self.assertEqual(c.review_selection,{1,3})
        # A fast horizontal stroke crosses the middle tile, even on a return pass.
        QTest.mousePress(c,left,shift,at(10,40))
        QTest.mouseMove(c,at(195,40))
        self.assertEqual(c.review_stroke,{1,2,3})
        QTest.mouseRelease(c,left,shift,at(10,40))
        self.assertEqual(c.review_selection,{1,2,3})
        QTest.mouseMove(c,at(35,50))
        QTest.keyClick(c,Qt.Key.Key_Q)
        self.assertEqual(c.review_marks,{1:'取れる',2:'取れる',3:'取れる'})

    def test_hover_shift_review(self):
        import json
        w=self.window
        c=w.canvas
        w.show()
        w.activateWindow()
        self.app.processEvents()
        def point(t):
            x,y,width,height=t.rect
            return QPoint(round((x+width/2)*c.scale),round((y+height/2)*c.scale))
        a,b,d=w.result.tiles[:3]
        def hover(t):
            QTest.mouseMove(c,point(t))
            self.app.processEvents()
        def toggle(t):
            QTest.mouseClick(c,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.ShiftModifier,point(t))
        hover(a)
        QTest.keyClick(c,Qt.Key.Key_Q)
        self.assertFalse(c.review_marks)
        c.review_enabled=True
        hover(a)
        QTest.keyClick(c,Qt.Key.Key_Q)
        self.assertEqual(c.review_marks,{a.index:'取れる'})
        toggle(a)
        toggle(b)
        toggle(d)
        toggle(d)
        self.assertEqual(c.review_selection,{a.index,b.index})
        hover(d)
        QTest.keyClick(c,Qt.Key.Key_3)
        QTest.keyClick(c,Qt.Key.Key_W)
        self.assertEqual(c.review_layers,{a.index:3,b.index:3})
        self.assertEqual(c.review_marks,{a.index:'取れない',b.index:'取れない'})
        QTest.keyClick(c,Qt.Key.Key_Escape)
        self.assertFalse(c.review_selection)
        hover(a)
        QTest.keyClick(c,Qt.Key.Key_E)
        QTest.keyClick(c,Qt.Key.Key_2)
        self.assertEqual(c.review_layers,{b.index:3})
        w.quick_debug()
        data=json.loads((w.quick_folder/'result1.json').read_text(encoding='utf8'))
        self.assertEqual(data['tiles'][0]['user_expected'],'検出がおかしい')
        self.assertEqual(data['tiles'][1]['user_expected_layer'],3)
        self.assertNotIn('user_expected',data['tiles'][2])
        self.assertFalse(c.review_selection)
        self.assertIsNone(c.review_snapshot)

    def test_missing_pattern_and_tooltip(self):
        import json
        from PySide6.QtCore import QEvent
        from PySide6.QtGui import QHelpEvent
        from PySide6.QtWidgets import QDialogButtonBox
        from mahjong_helper.core import Result,Tile
        w=self.window
        w.show()
        w.activateWindow()
        self.app.processEvents()
        c=w.canvas
        c.review_enabled=True
        w.settings.debug_mode=True
        w.settings.timeline_debug=False
        c.result=w.result=Result([Tile(1,(10,10,40,50),'五筒',.91)],[],face_size=(40,50))
        def point(x,y):
            return QPoint(round(x*c.scale),round(y*c.scale))
        def key(k):
            QTest.keyClick(c,k)
        def choose():
            d=QApplication.activeModalWidget()
            d.grid.setCurrentItem(d.grid.findItems('六筒',Qt.MatchFlag.MatchExactly)[0])
            d.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
        QTest.mouseMove(c,point(30,35))
        key(Qt.Key.Key_R)
        self.assertFalse(c.missing)
        with patch('mahjong_helper.ui.QToolTip.showText') as tip:
            pos=point(30,35)
            self.app.sendEvent(c,QHelpEvent(QEvent.Type.ToolTip,pos,c.mapToGlobal(pos)))
            self.assertIn('五筒',tip.call_args.args[1])
        QTimer.singleShot(0,choose)
        key(Qt.Key.Key_F)
        self.assertEqual(c.expected_patterns[1],'六筒')
        self.assertEqual(w.result.tiles[0].pattern,'五筒')
        w.activateWindow()
        self.app.processEvents()
        QTest.mouseMove(c,point(100,80))
        key(Qt.Key.Key_R)
        self.assertIn(-1,c.missing)
        key(Qt.Key.Key_E)
        self.assertFalse(c.missing)
        key(Qt.Key.Key_R)
        QTest.mousePress(c,Qt.MouseButton.LeftButton,pos=point(100,80))
        QTest.mouseMove(c,point(120,80))
        QTest.mouseRelease(c,Qt.MouseButton.LeftButton,pos=point(120,80))
        QTest.mouseMove(c,point(120,80))
        key(Qt.Key.Key_Q)
        key(Qt.Key.Key_2)
        QTimer.singleShot(0,choose)
        key(Qt.Key.Key_F)
        self.assertEqual(len(w.result.tiles),1)
        w.quick_debug()
        data=json.loads((w.quick_folder/'result1.json').read_text(encoding='utf8'))
        self.assertEqual(len(data['tiles']),1)
        self.assertEqual(data['tiles'][0]['user_expected_pattern'],'六筒')
        box=data['user_missing_tiles'][0]
        self.assertAlmostEqual(box['rect'][0],100,delta=2)
        self.assertEqual(box['user_expected'],'取れる')
        self.assertEqual(box['user_expected_layer'],2)
        self.assertEqual(box['user_expected_pattern'],'六筒')
        self.assertFalse(c.missing)
        self.assertFalse(c.expected_patterns)

    def test_review_qwe(self):
        from PySide6.QtGui import QContextMenuEvent
        c=self.window.canvas
        c.review_enabled=True
        t=self.window.result.tiles[0]
        x,y,w,h=t.rect
        point=QPoint(round((x+w/2)*c.scale),round((y+h/2)*c.scale))
        event=QContextMenuEvent(QContextMenuEvent.Reason.Mouse,point,c.mapToGlobal(point))
        for key,label in [(Qt.Key.Key_Q,'取れる'),(Qt.Key.Key_W,'取れない'),(Qt.Key.Key_E,'検出がおかしい')]:
            c.review_layers[t.index]=2
            QTimer.singleShot(0,lambda: QTest.keyClick(QApplication.activePopupWidget(),key))
            c.contextMenuEvent(event)
            self.assertEqual(c.review_marks[t.index],label)
        self.assertNotIn(t.index,c.review_layers)

    def test_reserved_queue_is_conditional(self):
        from tests.test_planner import example
        from mahjong_helper import planner
        w=self.window
        r=example()
        planner.apply_plan(r,w.settings,planner.search(r,w.settings))
        w.reservation=planner.reserve(r,(3,4))
        w.zero_held=True
        w.source='live'
        w.frame=object()
        w.validated_frame=True
        r.tiles=r.tiles[:2]
        r.tiles[1].state='取れる'
        r.pairs=[(1,2)]
        w.analyzed(w.generation,w.image,r)
        w.overlay.result=r
        w.start_pair_batch()
        self.assertEqual(len(w.batch_slots),1)
        self.assertTrue(w.batch_slots[0][2].reserved_move)
        w.invalidate(True)
        self.assertIsNone(w.batch_slots)

    def test_auto_trace_precedes_click_and_expires_without_wait(self):
        w = self.window
        w.settings.auto_pair_trace = True
        w.settings.pair_click_interval = 0
        w.running = True
        w.hwnd = 1
        h,width = w.image.shape[:2]
        w.frame = Frame(w.image,(0,0,width,h),(width,h))
        board = w.result
        w.overlay.result = board
        pair = board.pairs[0]
        def click(*args):
            self.assertIsNotNone(w.overlay.trace)
            self.assertIsNone(w.overlay.trace[2])
            return True
        with patch('mahjong_helper.ui.active',return_value=True), patch.object(
                w.provider,'capture',return_value=w.frame), patch.object(
                w.overlay,'place'), patch('mahjong_helper.capture.click_pair',side_effect=click):
            self.assertTrue(w.click_snapshot_pair(w.image,board,{1:pair},pair,automatic=True))
        self.assertEqual(w.overlay.trace[1],'#ff78c8')
        self.assertTrue(w.overlay.trace_timer.isActive())
        with patch('mahjong_helper.ui.time.monotonic',return_value=w.overlay.trace[2]+.01):
            w.overlay.advance_trace()
        self.assertIsNone(w.overlay.trace)
        self.assertFalse(w.overlay.trace_timer.isActive())
        w.running = False

    def test_queued_pairs_survive_a_changed_result(self):
        import copy
        w = self.window
        w.frame = object()
        w.validated_frame = True
        w.settings.pair_count = 1
        board = w.result
        board.pairs = [(1, 2), (3, 4), (5, 6)]
        w.overlay.result = board
        w.start_pair_batch()
        updated = copy.deepcopy(board)
        updated.pairs = [(4, 3), (7, 8)]
        w.last_debug = (w.image, updated, w.settings)
        w.overlay.result = updated
        w.start_pair_batch()
        self.assertEqual([item[-1] for item in w.batch_slots],
                         [(1, 2), (3, 4), (5, 6), (7, 8)])

    def test_mini_board_stays_fixed_when_list_overflows(self):
        mini = self.window.mini
        mini.sync(self.window.image, None)
        layout = (mini.board_height, mini.board_scale, mini.columns)
        mini.faces = [None] * 160
        mini.layout_faces()
        self.assertGreater(mini.scroll.maximum(), 0)
        mini.scroll.setValue(mini.scroll.maximum())
        self.assertEqual(layout, (mini.board_height, mini.board_scale, mini.columns))
        mini.faces.clear()
        mini.layout_faces()
        self.assertEqual(layout, (mini.board_height, mini.board_scale, mini.columns))

    def test_blocked_overlay_modes_keep_free_overlap_clear(self):
        import numpy as np
        from PySide6.QtGui import QImage, QPainter
        from mahjong_helper.core import Result, Tile
        overlay = self.window.overlay
        overlay.pixel_size = (40, 30)
        overlay.result = Result([Tile(1, (2, 2, 24, 24)),
                                 Tile(2, (18, 2, 20, 24), state='取れる')], [])
        overlay.set_gray_source(np.full((30, 40, 3), (10, 50, 210), dtype=np.uint8))
        def draw():
            image = QImage(40, 30, QImage.Format.Format_ARGB32)
            image.fill(0)
            painter = QPainter(image)
            overlay.paint_blocked(painter)
            painter.end()
            return image
        self.assertEqual(draw().pixelColor(2, 10).alpha(), 0)
        overlay.show_blocked = True
        self.assertEqual(draw().pixelColor(2, 10).name(), '#ffd166')
        overlay.grayscale_blocked = True
        image = draw()
        color = image.pixelColor(10, 10)
        self.assertEqual(color.alpha(), 255)
        self.assertEqual(color.red(), color.green())
        self.assertEqual(color.red(), color.blue())
        self.assertEqual(image.pixelColor(20, 10).alpha(), 0)

    def test_speed_settings_and_capture_details(self):
        from PySide6.QtWidgets import QCheckBox, QTabWidget
        from mahjong_helper.ui import AnalyzeJob
        from mahjong_helper.core import Settings
        w = self.window
        def configure():
            dialog = QApplication.activeModalWidget()
            tabs = dialog.findChild(QTabWidget)
            tabs.setCurrentIndex(tabs.count()-1)
            for check in tabs.currentWidget().findChildren(QCheckBox):
                check.setChecked(True)
            dialog.accept()
        QTimer.singleShot(0, configure)
        w.edit_settings()
        self.assertTrue(Settings.load(w.config_path).speed_game)
        job = AnalyzeJob(w.generation, w.image, w.settings, w.base, w.cache, 12.5)
        job.signals.done.connect(w.analyzed)
        job.run()
        self.assertEqual(w.result.performance['capture_ms'], 12.5)
        job.run()
        self.assertIn('前回差', w.speed_label.text())
        self.assertIn('画面取得', w.speed_label.text())
        self.assertTrue(w.overlay.speed.game)
        self.assertFalse(w.canvas.grab().isNull())

    def test_score_dialog_replays_and_compares(self):
        from mahjong_helper.score_dialog import ScoreDialog
        w = self.window
        w.settings.debug_mode = True
        w.canvas.review_marks[w.result.tiles[0].index] = '取れる'
        w.quick_debug()
        panel = ScoreDialog(w, w.debug_directory(), w.base, w.settings)
        for run in range(2):
            loop = QEventLoop()
            panel.worker.finished.connect(loop.quit)
            panel.start.click()
            QTimer.singleShot(10000, loop.quit)
            loop.exec()
            self.app.processEvents()
            self.assertFalse(panel.worker.isRunning())
            self.assertEqual(panel.table.rowCount(), 1)
            self.assertTrue(panel.report['boards'][0]['saved_settings'])
        self.assertIn('previous', panel.report['boards'][0]['rows'][0])
        panel.close()

    def test_mini_counts_only_free_tiles_by_face(self):
        from mahjong_helper.core import Result, Tile
        faces = ['花・赤', '花・青', '花・赤', '花・赤', None, None]
        tiles = [Tile(i, (0, 0, 32, 40), pattern=name) for i, name in enumerate(faces)]
        for tile in tiles:
            tile.state = '取れる'
        tiles[3].state = '判定不明'
        groups = self.window.mini.free_faces(Result(tiles, []))
        self.assertEqual([(t.pattern, n) for t, n in groups],
                         [('花・赤', 2), ('花・青', 1), (None, 1), (None, 1)])

    def test_mini_shows_board_and_access_with_no_controls(self):
        w = self.window
        self.assertTrue(w.mini_button.isHidden())
        w.toggle_mini()
        self.assertTrue(w.mini.isVisible())
        self.assertTrue(w.mini.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        self.assertIs(w.mini.result, w.canvas.result)
        self.assertFalse(w.mini.grab().isNull())
        w.toggle_mini()
        self.assertFalse(w.mini.isVisible())

    def test_hold_zero_waits_for_results_and_stops_on_release(self):
        w = self.window
        w.running = True
        w.source = 'live'
        down = {0}
        attempts = []
        def start():
            attempts.append(w.overlay.result)
            w.held_batch_result = w.overlay.result
        with patch('mahjong_helper.ui.active', return_value=True), \
                patch('mahjong_helper.capture.pressed_pair_numbers', side_effect=lambda: down.copy()), \
                patch.object(w, 'start_pair_batch', side_effect=start):
            w.overlay.result = None
            w.poll_pair_keys()
            w.overlay.result = w.result
            w.poll_pair_keys()
            w.poll_pair_keys()
            from copy import deepcopy
            w.overlay.result = deepcopy(w.result)
            w.poll_pair_keys()
            w.batch_slots = {1: (1, 2)}
            down.clear()
            w.poll_pair_keys()
            self.assertIsNone(w.batch_slots)
            w.poll_pair_keys()
        self.assertEqual(len(attempts), 2)
        self.assertIsNot(attempts[0], attempts[1])

    def test_render_edit_certify_and_reset(self):
        self.assertEqual(self.window.table.rowCount(), 12)
        self.window.show()
        self.app.processEvents()
        rendered = self.window.grab()
        self.assertFalse(rendered.isNull())
        Path('test-output').mkdir(exist_ok=True)
        rendered.save('test-output/ui-preview.png')
        self.window.table.item(0, 5).setText('?')
        self.assertEqual(self.window.result.pairs, [])
        self.window.certify()
        self.assertFalse(any(1 in pair for pair in self.window.result.pairs))
        self.window.reset_board()
        self.assertIsNone(self.window.result)
        # Wait for the asynchronous reconstruction to finish before closing.
        loop = QEventLoop()
        QTimer.singleShot(250, loop.quit)
        loop.exec()

    def test_correct_board_position_and_level(self):
        self.window.table.item(0, 9).setText('1')
        self.window.reproject()
        tile = self.window.result.tiles[0]
        self.assertAlmostEqual(tile.board_x, (tile.rect[0]+6)/60)
        self.assertEqual(tile.level, 1)
        self.assertFalse(self.window.result.certified)

    def test_normal_drag_does_not_add_tile(self):
        before = len(self.window.result.tiles)
        self.window.handle_selection((1, 1, 60, 80))
        self.assertEqual(len(self.window.result.tiles), before)

    def test_preview_keeps_other_tinted_pair_and_its_color(self):
        w = self.window
        result = w.result
        first = result.pairs[0]
        other = next(pair for pair in result.pairs if set(first).isdisjoint(pair))
        result.pairs = [first, other]
        w.settings.pair_count = 2
        original = w.image
        changed = original.copy()
        tiles = {tile.index: tile for tile in result.tiles}
        for index in first:
            x,y,width,height = map(round, tiles[index].rect)
            changed[y:y+height,x:x+width] = (48,82,35)
        x,y,width,height = map(round, tiles[other[0]].rect)
        crop = changed[y:y+height,x:x+width]
        crop[:] = (crop*.8).astype(crop.dtype)
        w.image = changed
        w.update_pair_preview()
        self.assertEqual(w.canvas.result.pairs, [other])
        self.assertEqual(w.overlay.result.preview_colors[other], 1)
        deadline = w.preview_deadline
        w.result = None
        w.update_pair_preview()
        self.assertEqual(w.preview_deadline, deadline)
        self.assertEqual(w.canvas.result.pairs, [other])

    def test_live_changes_clear_stale_results(self):
        self.window.source = 'live'
        self.window.hwnd = 123
        self.window.running = True
        self.window.gate.reset()
        frame = Frame(self.window.image.copy(), (10, 10, 700, 460), (700, 460))
        for _ in range(3):
            self.window.captured(self.window.generation, frame, None)
        loop = QEventLoop()
        QTimer.singleShot(250, loop.quit)
        loop.exec()
        self.assertTrue(self.window.result.pairs)
        tile = self.window.result.tiles[0]
        x,y,w,h = map(round,tile.rect)
        highlighted = frame.image.copy()
        highlighted[y:y+h,x:x+w] = (highlighted[y:y+h,x:x+w] * .8).astype(highlighted.dtype)
        result = self.window.result
        self.window.captured(self.window.generation, Frame(highlighted,frame.screen_rect,frame.client_size),None)
        self.assertIs(self.window.result, result)
        self.assertIs(self.window.overlay.result, result)
        changed = frame.image.copy()
        changed[30:110, 200:260] = (48, 82, 35)
        self.window.captured(self.window.generation, Frame(changed, frame.screen_rect, frame.client_size), None)
        self.assertIsNone(self.window.result)
        self.assertIsNone(self.window.overlay.result)
        self.assertEqual(self.window.table.rowCount(), 0)

    def test_follow_hides_inactive_and_rebuilds_on_resize(self):
        self.window.source = 'live'
        self.window.hwnd = 123
        self.window.running = True
        self.window.frame = Frame(self.window.image, (10, 10, 700, 460), (700, 460))
        self.window.overlay.result = self.window.result
        self.window.validated_frame = True
        with patch('mahjong_helper.ui.active', return_value=False):
            self.window.follow_target()
        self.assertFalse(self.window.validated_frame)
        self.assertFalse(self.window.overlay.isVisible())
        with patch('mahjong_helper.ui.active', return_value=True), patch('mahjong_helper.ui.client_geometry', return_value=(10, 10, 900, 600)):
            self.window.follow_target()
        self.assertIsNone(self.window.result)
        self.assertIsNone(self.window.frame)

    def test_region_can_be_redrawn_from_full_image(self):
        self.window.settings.ignored_regions = [[0,0,.1,.1]]
        self.window.settings.stock_regions = [[.5,.5,.2,.2]]
        original = self.window.image
        with patch.object(self.window, 'recognize'):
            for rect in [(5, 6, 30, 40), (45, 50, 35, 45)]:
                self.window.reset_region()
                self.assertFalse(self.window.settings.ignored_regions or self.window.settings.stock_regions)
                self.assertEqual(self.window.zone_list.count(), 0)
                self.assertIs(self.window.image, original)
                self.window.handle_selection(rect)
                x, y, w, h = rect
                self.assertTrue((self.window.image == original[y:y+h, x:x+w]).all())
                self.assertFalse(self.window.selecting_region)

    def test_click_selects_tile_and_table_row(self):
        tile = self.window.result.tiles[0]
        x, y, w, h = tile.rect
        point = QPoint(round((x+w/2)*self.window.canvas.scale), round((y+h/2)*self.window.canvas.scale))
        QTest.mouseClick(self.window.canvas, Qt.MouseButton.LeftButton, pos=point)
        self.assertEqual(self.window.canvas.selected_tile, tile.index)
        self.assertEqual(self.window.table.currentRow(), 0)
        self.assertFalse(self.window.tile_preview.pixmap().isNull())

    def test_registration_dialog_saves_and_reclassifies_in_place(self):
        # Start with an unregistered board. Register the chosen face via the
        # same dialog as a user, then verify another copy and saved settings.
        self.window.settings.templates = []
        self.window.result = Recognizer(self.window.settings, self.directory).analyze(self.window.image)
        self.window.show_result()
        tile = self.window.result.tiles[0]
        x, y, w, h = tile.rect
        original_rects = [t.rect for t in self.window.result.tiles]
        before = self.window.image[y:y+h, x:x+w].copy()
        def accept():
            dialog = self.app.activeModalWidget()
            self.assertIsInstance(dialog, QDialog)
            dialog.findChild(QComboBox, 'template_pattern').setEditText('registered_from_selection')
            dialog.findChild(QLineEdit, 'template_group').setText('test_group')
            Path('test-output').mkdir(exist_ok=True)
            dialog.grab().save('test-output/registration-preview.png')
            dialog.accept()
        self.window.pick_tile(tile.index)
        QTimer.singleShot(50, accept)
        self.window.register_selected_template()
        self.assertEqual(len(self.window.settings.templates), 1)
        saved = self.window.settings.load(self.window.config_path)
        self.assertEqual(saved.templates[0]['id'], 'registered_from_selection')
        import numpy as np
        self.assertTrue(np.array_equal(read_image(self.directory/saved.templates[0]['path']), before))
        self.assertEqual([t.rect for t in self.window.result.tiles], original_rects)
        self.assertEqual(sum(t.pattern == 'registered_from_selection' for t in self.window.result.tiles), 4)
        self.assertEqual(self.window.canvas.selected_tile, tile.index)
        def accept_existing():
            dialog = self.app.activeModalWidget()
            self.assertEqual(dialog.findChild(QComboBox, 'template_pattern').currentText(), 'registered_from_selection')
            self.assertEqual(dialog.findChild(QLineEdit, 'template_group').text(), 'test_group')
            dialog.accept()
        QTimer.singleShot(30, accept_existing)
        self.window.register_selected_template()
        self.assertEqual(len(self.window.settings.templates), 2)
        self.assertTrue(all(t['group'] == 'test_group' for t in self.window.settings.templates))

    def test_registration_cancel_keeps_templates(self):
        self.window.pick_tile(self.window.result.tiles[0].index)
        count = len(self.window.settings.templates)
        QTimer.singleShot(30, lambda: self.app.activeModalWidget().reject())
        self.window.register_selected_template()
        self.assertEqual(len(self.window.settings.templates), count)

    def test_attachment_selection_registration_workflow(self):
        from mahjong_helper.core import infer_size
        from tests.test_attachment import IMAGE, contains
        self.window.settings.templates = []
        self.window.settings.flat_board = False
        self.window.image = read_image(IMAGE)
        width, height = infer_size(self.window.image)
        self.window.settings.tile_width, self.window.settings.tile_height = width, height
        self.window.canvas.set_image(self.window.image)
        self.window.result = Recognizer(self.window.settings, self.directory).analyze(self.window.image)
        self.window.show_result()
        self.window.show()
        self.app.processEvents()
        tile = next(t for t in self.window.result.tiles if contains(t.rect, (114, 101)))
        self.window.pick_tile(tile.index)
        def accept():
            dialog = self.app.activeModalWidget()
            dialog.findChild(QComboBox, 'template_pattern').setEditText('南')
            dialog.grab().save('test-output/attachment-registration.png')
            dialog.accept()
        QTimer.singleShot(30, accept)
        self.window.register_selected_template()
        self.assertEqual(sum(t.pattern == '南' for t in self.window.result.tiles), 4)
        self.assertEqual(len(self.window.result.tiles), 19)
        self.assertEqual(len(self.window.result.pairs), 1)
        self.app.processEvents()
        self.window.grab().save('test-output/attachment-ui.png')

    def confirm_matching_pair(self):
        self.window.settings.flat_board = False
        self.window.settings.auto_pairs = False
        self.window.result = Recognizer(self.window.settings, self.directory).analyze(self.window.image)
        self.window.show_result()
        a = self.window.result.tiles[0]
        b = next(t for t in self.window.result.tiles[1:] if t.pattern == a.pattern)
        self.window.pick_tile(a.index)
        self.window.confirm_accessibility()
        self.assertFalse(self.window.result.pairs)
        self.window.pick_tile(b.index)
        self.window.confirm_accessibility()
        self.assertEqual(len(self.window.result.pairs), 1)
        return a.index, b.index

    def test_manual_pair_draws_actual_line(self):
        from PySide6.QtGui import QImage, QPainter, QColor
        from mahjong_helper.ui import paint_hints
        from mahjong_helper.core import Tile, Result, evaluate, Settings
        result = Result([Tile(1, (10, 10, 60, 80), 'a', access_confirmed=True),
                         Tile(2, (210, 10, 60, 80), 'a', access_confirmed=True)], [])
        evaluate(result, Settings(), certified=False)
        image = QImage(300, 150, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        paint_hints(painter, result, 0, False)
        painter.end()
        self.assertEqual(image.pixelColor(140, 50), QColor('#00e5ff'))
        result.pairs.clear()
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        paint_hints(painter, result, 0, False)
        painter.end()
        self.assertEqual(image.pixelColor(140, 50).alpha(), 0)

    def test_manual_confirmation_can_be_cleared(self):
        self.confirm_matching_pair()
        self.assertIn('手動確認', self.window.pair_banner.text())
        self.window.clear_accessibility()
        self.assertFalse(self.window.result.pairs)

    def test_live_resume_preserves_checks_until_image_changes(self):
        self.confirm_matching_pair()
        self.window.source = 'live'
        self.window.hwnd = 123
        original = self.window.image.copy()
        frame = Frame(original, (10, 10, original.shape[1], original.shape[0]), (700, 460))
        self.window.frame = frame
        self.window.start()
        self.assertEqual(len(self.window.result.pairs), 1)
        self.assertFalse(self.window.validated_frame)
        self.window.captured(self.window.generation, frame, None)
        self.assertTrue(self.window.validated_frame)
        self.assertEqual(len(self.window.result.pairs), 1)
        changed = original.copy()
        changed[0:100, 0:100] = 0
        self.window.captured(self.window.generation, Frame(changed, frame.screen_rect, frame.client_size), None)
        self.assertIsNone(self.window.result)
        self.assertEqual(len(self.window.overlay.result.pairs), 1)
        deadline = self.window.preview_deadline
        with patch('mahjong_helper.ui.time.monotonic', return_value=deadline+.01):
            self.window.follow_target()
        self.assertIsNone(self.window.overlay.result)

    def test_live_resume_drops_checks_if_capture_size_changes_first(self):
        import cv2
        self.confirm_matching_pair()
        self.window.source = 'live'
        self.window.hwnd = 123
        self.window.frame = Frame(self.window.image, (0, 0, 700, 460), (700, 460))
        self.window.start()
        resized = cv2.resize(self.window.image, (1400, 920))
        self.window.captured(self.window.generation, Frame(resized, (0, 0, 1400, 920), (1400, 920)), None)
        self.assertIsNone(self.window.result)
        self.assertIsNone(self.window.overlay.result)

    def test_pair_report_image_displays_line_after_explicit_checks(self):
        from mahjong_helper.core import Settings, infer_size, write_image
        image = read_image(Path(__file__).parent/'fixtures'/'pair_report_board.png')
        write_image(self.directory/'five.png', image[178:288, 698:773])
        width, height = infer_size(image)
        self.window.settings = Settings(tile_width=width, tile_height=height,
            auto_pairs=False, templates=[{'id':'五萬', 'group':'五萬', 'path':'five.png'}])
        self.window.image = image
        self.window.canvas.set_image(image)
        self.window.result = Recognizer(self.window.settings, self.directory).analyze(image)
        self.window.show_result()
        self.assertFalse(self.window.result.pairs)
        candidates = [t for t in self.window.result.tiles if t.pattern == '五萬']
        self.assertEqual(len(candidates), 2)
        # Simulates user accessibility input; does not prove the pictured tiles
        # are automatically known to be removable from this screenshot alone.
        for tile in candidates:
            self.window.pick_tile(tile.index)
            self.window.confirm_accessibility()
        self.assertEqual(len(self.window.result.pairs), 1)
        self.window.show()
        self.app.processEvents()
        self.window.grab().save('test-output/pair-line-ui.png')
        self.window.canvas.grab().save('test-output/pair-line-board.png')

    def test_auto_pairs_live_updates_without_any_manual_check(self):
        from mahjong_helper.core import Settings, infer_size, write_image, StabilityGate
        image = read_image(Path(__file__).parent/'fixtures'/'pair_report_board.png')
        write_image(self.directory/'five.png', image[178:288, 698:773])
        width, height = infer_size(image)
        self.window.settings = Settings(tile_width=width, tile_height=height,
            templates=[{'id':'五萬', 'group':'五萬', 'path':'five.png'}])
        self.window.gate = StabilityGate(self.window.settings)
        self.window.image = image
        self.window.canvas.set_image(image)
        self.window.result = Recognizer(self.window.settings, self.directory).analyze(image)
        self.window.show_result()
        self.assertEqual(len(self.window.result.pairs), 1)
        self.assertFalse(any(t.access_confirmed for t in self.window.result.tiles))
        # The adjacent top-front seven/ six tiles are side-blocked, even though
        # the pre-existing yellow annotations look like continuous border ribs.
        for tile in self.window.result.tiles:
            if tile.index in (1, 2):
                self.assertNotEqual(tile.state, '取れる')
        self.window.show()
        self.app.processEvents()
        self.window.canvas.grab().save('test-output/auto-pair-board.png')
        self.window.grab().save('test-output/auto-pair-ui.png')
        frame = Frame(image, (0, 0, image.shape[1], image.shape[0]), (image.shape[1], image.shape[0]))
        self.window.source, self.window.hwnd, self.window.frame = 'live', 123, frame
        self.window.start()
        self.window.captured(self.window.generation, frame, None)
        self.assertEqual(len(self.window.overlay.result.pairs), 1)
        self.assertTrue(self.window.validated_frame)
        changed = image.copy()
        changed[176:295, 698:790] = (90, 60, 30)
        next_frame = Frame(changed, frame.screen_rect, frame.client_size)
        self.window.captured(self.window.generation, next_frame, None)
        self.assertIsNone(self.window.overlay.result)
        for _ in range(2):
            self.window.captured(self.window.generation, next_frame, None)
        loop = QEventLoop()
        QTimer.singleShot(350, loop.quit)
        loop.exec()
        self.assertIsNotNone(self.window.result)
        self.assertFalse(self.window.result.pairs)
        self.assertFalse(any(t.access_confirmed for t in self.window.result.tiles))


if __name__ == '__main__':
    unittest.main()
