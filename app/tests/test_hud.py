import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt,QPoint
from PySide6.QtTest import QTest
from mahjong_helper import hud,core


class HudTests(TestCase):
    def setUp(self):
        self.app=QApplication.instance() or QApplication([])
        self.hud=hud.Dashboard()
        self.owner=SimpleNamespace(hud=self.hud)
        self.addCleanup(self.hud.close)

    def test_switch_rect_and_styles(self):
        from PySide6.QtGui import QImage,QPainter
        cfg = core.Settings(hud_auto=True,hud_enabled=True,hud_sizes={'auto':130},hud_charts=list(hud.NAMES))
        cfg.hud_positions['auto'] = [.6,.3]
        image = QImage(1200,800,QImage.Format_ARGB32)
        for theme in ('mech','retro','tile'):
            cfg.hud_theme = theme
            cfg.validate()
            self.hud.configure(cfg)
            painter = QPainter(image)
            try:
                self.hud.draw(painter,1200,800,True)
            finally:
                painter.end()
        with patch.object(hud.capture.user,'SetWindowPos') as place, patch.object(hud.capture.user,'SetWindowDisplayAffinity'):
            self.hud.sync((-1500,40,1200,800),cfg)
            self.assertEqual(place.call_args.args[2:6],(-894,265,190,49))

    def test_circle_frequency(self):
        import numpy as np
        from mahjong_helper.loopback import analyse
        t=np.arange(2048)/48000
        def peak(freq):
            wave = analyse((.1*np.sin(2*np.pi*freq*t))[:,None],48000)[0]
            return np.argmax(wave[:61])
        self.assertGreater(peak(8000)-peak(150),25)

    def test_preview_menu_scaled(self):
        import numpy as np
        from mahjong_helper.ui import Canvas
        from PySide6.QtGui import QContextMenuEvent
        canvas = Canvas()
        canvas.hud = self.hud
        self.hud.configure(core.Settings(hud_auto=True))
        canvas.image = np.zeros((800,1200,3),np.uint8)
        canvas.scale = .5
        clicked=[]
        canvas.hud_menu.connect(lambda key,pos:clicked.append(key))
        point=(self.hud.parts[0].layout(1200,800)[0].center()*.5).toPoint()
        canvas.contextMenuEvent(QContextMenuEvent(QContextMenuEvent.Mouse,point,point))
        self.assertEqual(clicked,['auto'])

    def test_independent_designs(self):
        from PySide6.QtGui import QImage,QPainter
        from tempfile import TemporaryDirectory
        from pathlib import Path
        cfg=core.Settings(hud_enabled=True,hud_auto=True,hud_charts=list(hud.NAMES))
        for offset in range(4):
            cfg.hud_designs={key:list(hud.designs(key))[(i+offset)%4]
                             for i,key in enumerate(hud.SIZES)}
            cfg.validate()
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'settings.json'
                cfg.save(path)
                self.assertEqual(core.Settings.load(path).hud_designs,cfg.hud_designs)
            self.hud.configure(cfg)
            im=QImage(1200,800,QImage.Format_ARGB32)
            painter=QPainter(im)
            try:
                self.hud.draw(painter,1200,800,True)
            finally:
                painter.end()
            self.assertFalse(self.hud.grab().isNull())
        cfg.hud_designs['auto']='unknown'
        with self.assertRaises(ValueError):
            cfg.validate()

    def test_history_and_migration(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'settings.json'
            path.write_text('{"hud_enabled":true,"hud_charts":["vu"],"hud_sizes":{"vu":120},"hud_positions":{"vu":[0,1]}}')
            cfg=core.Settings.load(path)
        self.hud.configure(cfg)
        self.assertFalse(self.hud.audio_enabled)
        self.assertEqual(cfg.hud_sizes['history'],120)
        self.assertEqual(cfg.hud_positions['history'],[0,1])
        for n in range(6):
            self.hud.record('2枚のクリック送信完了',{'pair':(n,n+1)})
        self.assertFalse(self.hud.record('先読み',{}))
        self.assertEqual(len(self.hud.history),4)
        self.assertEqual(self.hud.history[0][1:],('ペア送信','#5 #6'))

    def test_live_draft_cancel_and_save(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from mahjong_helper import ui
        from PySide6.QtWidgets import QDialog,QComboBox,QPushButton,QColorDialog
        from PySide6.QtGui import QColor
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'settings.json'
            path.write_text('{"hud_enabled":true}')
            original=path.read_bytes()
            window=ui.MainWindow(path)
            try:
                def change(dialog):
                    for box in dialog.findChildren(QComboBox):
                        if box.findData('pulse')>=0:
                            box.setCurrentIndex(box.findData('pulse'))
                    next(b for b in dialog.findChildren(QPushButton) if b.text()=='全体の主色を選択…').click()
                    self.assertEqual(window.canvas.hud_preview.designs['line'],'pulse')
                    self.assertEqual(window.canvas.hud_preview.colors['auto'],'#55bbdd')
                    self.assertFalse(window.hud.colors)
                    self.assertEqual(path.read_bytes(),original)
                    return accept
                with patch.object(QDialog,'exec',change),patch.object(QColorDialog,'getColor',return_value=QColor('#55bbdd')):
                    for accept in (0,1):
                        window.edit_settings()
                        self.assertIsNone(window.canvas.hud_preview)
                        if not accept:
                            self.assertEqual(path.read_bytes(),original)
                            self.assertFalse(window.hud.colors)
                self.assertEqual(core.Settings.load(path).hud_colors,dict.fromkeys(hud.SIZES,'#55bbdd'))
            finally:
                window.close()

    def test_heatmap_new_board(self):
        from mahjong_helper.ui import same_queue_tile
        st = self.hud.stats
        faces = [core.Tile(i,(i*10,0,8,8),'東') for i in range(16)]
        for empty in (True,False):
            st.resolve(faces[:2],False,same_queue_tile)
            st.submit(faces[2:4],(80,160),False,2)
            st.resolve(faces[:2],False,same_queue_tile)
            self.assertEqual(sum(st.grid),2)
            if empty:
                st.resolve([],False,same_queue_tile)
            st.submit(faces[:1],(80,160),False,3)
            st.resolve(faces,False,same_queue_tile)
            self.assertEqual(sum(st.grid),0)
            self.assertIsNone(st.last)
            self.assertFalse(st.pending)

    def test_target_render_and_expire(self):
        from mahjong_helper.ui import Overlay
        from PySide6.QtGui import QImage,QPainter
        overlay = Overlay()
        self.addCleanup(overlay.close)
        overlay.begin_target([(10,10,40,60),(80,10,40,60)])
        image = QImage(140,80,QImage.Format_ARGB32)
        image.fill(Qt.transparent)
        with QPainter(image) as painter:
            overlay.paint_target(painter)
        for x in (30,100):
            self.assertTrue(image.pixelColor(x,40).alpha())
        overlay.target_start -= 1
        overlay.advance_target()
        self.assertFalse(overlay.target_rects)
        self.assertFalse(overlay.target_timer.isActive())

    def test_numeric_lock(self):
        from mahjong_helper import appearance
        from PySide6.QtGui import QWheelEvent, QContextMenuEvent
        from PySide6.QtWidgets import QToolButton
        for cls in (appearance.Number,appearance.Decimal):
            box = cls()
            self.addCleanup(box.close)
            box.setAttribute(Qt.WA_DontShowOnScreen)
            box.show()
            box.setValue(3)
            self.assertTrue(box.isReadOnly())
            for locked in (True,False):
                event = QWheelEvent(QPoint(),QPoint(),QPoint(),QPoint(0,120),
                    Qt.NoButton,Qt.NoModifier,Qt.ScrollUpdate,False)
                QApplication.sendEvent(box,event)
                self.assertEqual(box.value(),3)
                if locked:
                    QApplication.sendEvent(box.lineEdit(),QContextMenuEvent(QContextMenuEvent.Mouse,QPoint(),QPoint()))
                    self.assertFalse(box.isReadOnly())
            QTest.keyClick(box,Qt.Key_Up)
            self.assertEqual(box.value(),4)
            QTest.keyClick(box,Qt.Key_Return)
            self.assertTrue(box.isReadOnly())
            QTest.mouseClick(box.findChild(QToolButton),Qt.LeftButton)
            self.assertFalse(box.isReadOnly())

    def test_stats(self):
        from mahjong_helper.ui import same_queue_tile
        st=self.hud.stats
        st.start=1
        faces=[core.Tile(1,(0,0,8,8),'東'),core.Tile(2,(110,70,8,8),'東')]
        st.submit(faces,(80,120),True,2)
        st.resolve(faces,False,same_queue_tile)
        st.submit(faces,(80,120),True,3)
        st.resolve(faces,True,same_queue_tile)
        self.assertFalse(sum(st.grid))
        remaining=[core.Tile(3,(30,30,8,8),'中')]
        st.submit(faces,(80,120),True,4)
        st.resolve(remaining,False,same_queue_tile)
        self.assertIsNone(st.speed(4))
        self.assertEqual((st.grid[0],st.grid[-1]),(1,1))
        faces[1].visual['stock']=True
        st.submit(faces,(80,120),True,4.5)
        st.resolve(remaining,False,same_queue_tile)
        self.assertEqual(sum(st.grid),3)
        self.assertEqual(st.speed(4.5),2)
        self.assertEqual(st.speed(5),1)
        self.hud.clear_data()
        self.assertEqual(sum(self.hud.stats.grid),0)

    def test_position_pixels(self):
        import numpy as np
        from mahjong_helper import ui
        from PySide6.QtWidgets import QDialog,QSpinBox
        cfg=core.Settings(hud_enabled=True,hud_charts=['cpu'])
        self.hud.configure(cfg)
        self.owner=ui.Canvas()
        self.owner.hud=self.hud
        self.owner.canvas=ui.Canvas()
        self.owner.canvas.image=np.zeros((720,1280,3),np.uint8)
        self.owner.canvas.scale=.4
        def change(dialog):
            x,y=dialog.findChildren(QSpinBox)
            x.setValue(100)
            x.stepUp()
            y.setValue(42)
            self.assertEqual(self.hud.parts[0].layout(1280,720)[0].getRect()[:2],(101,42))
            return accept
        with patch.object(QDialog,'exec',change):
            for accept in (0,1):
                self.assertEqual(ui.MainWindow.position_hud(self.owner,'cpu',cfg),bool(accept))
                if not accept:
                    self.assertEqual(cfg.hud_positions['cpu'],core.Settings().hud_positions['cpu'])
        self.hud.configure(cfg)
        self.assertEqual(self.hud.parts[0].layout(1280,720)[0].getRect()[:2],(101,42))
        for design in hud.designs('cpu'):
            self.assertEqual(hud.palette(design,'neon'),hud.THEMES['neon'])

    def test_retired_dog_design(self):
        cfg=core.Settings(hud_designs={'auto':'dog','line':'glass'})
        cfg.validate()
        self.assertEqual(cfg.hud_designs,{'auto':'cat','line':'glass'})
        self.assertNotIn('dog',hud.designs('auto'))

    def test_all_style_variants(self):
        from PySide6.QtGui import QImage,QPainter
        cfg=core.Settings(hud_auto=True,hud_enabled=True,hud_charts=list(hud.NAMES))
        for style in hud.designs('auto'):
            cfg.hud_designs=dict.fromkeys(hud.SIZES,style)
            cfg.validate()
            self.hud.configure(cfg)
            im=QImage(1280,800,QImage.Format_ARGB32)
            painter=QPainter(im)
            try:
                self.hud.draw(painter,1280,800,True)
            finally:
                painter.end()

    def test_snap_modifiers(self):
        import numpy as np
        from mahjong_helper.ui import Canvas
        from PySide6.QtCore import QPointF
        c=Canvas()
        c.image=np.zeros((800,1200,3),np.uint8)
        c.hud=self.hud
        c.scale=2
        c.drag_notice=hud.Part('line',[0,0])
        c.hud.parts=[c.drag_notice,hud.Part('auto',[100/1054,200/762])]
        c.drag_origin=(0,0)
        c.notice_offset=(0,0)
        def move(mod):
            c.move_notice(QPointF(205,54),mod)
            x,y=c.drag_notice.position
            return round(964*x,3),round(694*y,3)
        self.assertEqual(move(Qt.NoModifier),(102,27))
        self.assertEqual(move(Qt.AltModifier),(102.5,27))
        self.assertEqual(move(Qt.ShiftModifier),(102,0))
        self.assertEqual(move(Qt.ControlModifier),(100,27))
        self.assertEqual(move(Qt.ShiftModifier|Qt.ControlModifier),(100,0))
        self.assertTrue(c.guides)

    def test_named_preset(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from mahjong_helper import ui
        from PySide6.QtWidgets import QDialog,QPushButton,QInputDialog,QComboBox
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'settings.json'
            path.write_text('{"hud_enabled":true,"window_title":"original"}')
            window=ui.MainWindow(path)
            try:
                def change(dialog):
                    controls=dialog.findChildren(QComboBox)
                    styles=[c for c in controls if c.findData('cat')>=0]
                    buttons={b.text():b for b in dialog.findChildren(QPushButton)}
                    styles[0].setCurrentIndex(styles[0].findData('cat'))
                    buttons['編集中の設定を新規登録'].click()
                    styles[0].setCurrentIndex(0)
                    buttons['読み込んでプレビュー'].click()
                    self.assertEqual(styles[0].currentData(),'cat')
                    self.assertFalse(window.settings.hud_designs)
                    return 1
                with patch.object(QDialog,'exec',change),patch.object(QInputDialog,'getText',return_value=('猫好き',True)):
                    window.edit_settings()
                saved=core.Settings.load(path)
                self.assertIn('cat',saved.hud_designs.values())
                self.assertEqual(saved.window_title,'original')
                self.assertNotIn('window_title',(path.parent/'user-presets.json').read_text(encoding='utf8'))
            finally:
                window.close()

    def test_settings_navigation_and_help(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from mahjong_helper import ui
        from PySide6.QtWidgets import QDialog,QListWidget,QComboBox,QPushButton,QMessageBox
        with TemporaryDirectory() as tmp:
            window=ui.MainWindow(Path(tmp)/'settings.json')
            try:
                def inspect(dialog):
                    menu=next(w for w in dialog.findChildren(QListWidget) if w.accessibleName()=='設定カテゴリー')
                    section=dialog.findChild(ui.QWidget,'funTabs')
                    menu.setCurrentItem(menu.findItems('お遊び',Qt.MatchExactly)[0])
                    self.assertEqual(section.count(),6)
                    section.setCurrentIndex(4)
                    preview=next(b for b in dialog.findChildren(QPushButton) if b.text()=='取得音を試聴')
                    self.assertTrue(preview.isVisibleTo(dialog))
                    section.setCurrentIndex(0)
                    self.assertFalse(preview.isVisibleTo(dialog))
                    menu.setCurrentItem(menu.findItems('認識・盤面',Qt.MatchExactly)[0])
                    help_button=next(b for b in dialog.findChildren(QPushButton) if b.accessibleName()=='柄を採用する最低一致度の説明')
                    with patch.object(QMessageBox,'information') as info:
                        help_button.click()
                        info.assert_called_once()
                    return 0
                with patch.object(QDialog,'exec',inspect):
                    window.edit_settings()
            finally:
                window.close()

    def test_keys(self):
        with patch.object(hud.capture.user,'GetAsyncKeyState',return_value=0):
            self.assertEqual(hud.numbers(self.owner,{3}),{3})
            self.hud.latched=True
            self.assertEqual(hud.numbers(self.owner,set()),{0})
            self.assertEqual(hud.numbers(self.owner,{0}),set())
            self.assertFalse(self.hud.latched)
            self.assertEqual(hud.numbers(self.owner,{0}),set())
            hud.numbers(self.owner,set())
            self.assertEqual(hud.numbers(self.owner,{0}),{0})
        with patch.object(hud.capture.user,'GetAsyncKeyState',return_value=32768):
            self.hud.latched=True
            self.assertEqual(hud.numbers(self.owner,set()),set())
            self.assertFalse(self.hud.latched)

    def test_independent_controls(self):
        from mahjong_helper.ui import Canvas
        import numpy as np
        changes=[]
        self.hud.toggle.connect(lambda:changes.append(True))
        settings=core.Settings(hud_auto=True)
        self.hud.configure(settings)
        self.assertEqual([p.name for p in self.hud.parts],['auto'])
        QTest.mouseClick(self.hud,Qt.LeftButton,pos=QPoint(100,18))
        self.assertEqual(changes,[True])
        settings.hud_enabled=True
        self.hud.configure(settings)
        canvas=Canvas()
        canvas.hud=self.hud
        canvas.image=np.zeros((800,1200,3),np.uint8)
        canvas.resize(1200,800)
        canvas.notice_moved.connect(lambda:changes.append(canvas.drag_notice.name))
        for part in self.hud.parts:
            rect,_=part.layout(1200,800)
            start=rect.center().toPoint()
            end=start+QPoint(10,10)
            old=part.position[:]
            QTest.mousePress(canvas,Qt.LeftButton,pos=start)
            QTest.mouseRelease(canvas,Qt.LeftButton,pos=end)
            self.assertNotEqual(part.position,old)
            self.assertEqual(changes[-1],part.name)
        self.assertEqual(len(changes),5)
        self.assertFalse(self.hud.latched)
        self.assertFalse(canvas.grab().isNull())
        settings.hud_auto=False
        self.hud.configure(settings)
        self.assertEqual(len(self.hud.parts),3)
        self.hud.latched=True
        self.hud.dismiss()
        self.assertFalse(self.hud.latched)

    def test_data(self):
        self.hud.observe(core.Result([core.Tile(1,(0,0,20,30),'白'),core.Tile(2,(30,0,20,30))],[]),range(12))
        self.assertEqual((self.hud.known,self.hud.total,len(self.hud.values)),(1,2,10))
        self.assertFalse(self.hud.grab().isNull())
        self.assertEqual(hud.position((30,50,800,600),(268,146),(1,1)),(562,504))
        self.assertFalse(core.Settings().hud_enabled)
        with self.assertRaises(ValueError):
            core.Settings(hud_position=[0,2]).validate()

    def test_individual_style_and_audio(self):
        from PySide6.QtGui import QImage,QPainter
        s=core.Settings(hud_enabled=True,hud_auto=True,hud_sizes={'line':150,'auto':200},
                        hud_theme='jade',hud_colors={'line':'#ffccee'},hud_charts=list(hud.NAMES))
        s.validate()
        self.hud.configure(s)
        self.assertTrue(self.hud.audio_enabled)
        self.assertEqual(self.hud.width(),292)
        self.assertEqual(self.hud.parts[0].layout(1280,720)[0].width(),354)
        self.assertEqual(self.hud.parts[1].layout(1280,720)[0].width(),174)
        self.assertNotIn('scatter',hud.NAMES)
        im=QImage(1280,720,QImage.Format_ARGB32)
        p=QPainter(im)
        self.hud.draw(p,1280,720,True)
        p.end()
        s.hud_charts=['line','suits']
        self.hud.configure(s)
        self.assertFalse(self.hud.audio_enabled)
        s.hud_sizes['auto']=201
        with self.assertRaises(ValueError):
            s.validate()

    def test_output_meter(self):
        import numpy as np
        from mahjong_helper.loopback import analyse
        t=np.arange(2048)/48000
        silence=analyse(np.zeros((2048,2)),48000)
        self.assertEqual(max(silence[0]),0)
        wave,bands,volume=analyse((.2*np.sin(2*np.pi*440*t))[:,None],48000)
        self.assertEqual((len(wave),len(bands)),(120,24))
        self.assertGreater(volume,.1)
        self.assertGreater(max(bands),.5)
        self.assertLess(bands[-1],max(bands))

    def test_legacy_chart_settings(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            f=Path(d)/'settings.json'
            f.write_text('{"hud_enabled":true,"hud_charts":["line","scatter"],"hud_positions":{"scatter":[1,1]}}')
            s=core.Settings.load(f)
            self.assertEqual(s.hud_charts,['line'])
            self.assertNotIn('scatter',s.hud_positions)
            self.assertTrue(s.hud_auto)
