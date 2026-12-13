import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication,QComboBox,QDialog
from mahjong_helper import appearance,core,ui


class AppearanceTests(TestCase):
    def setUp(self):
        self.app=QApplication.instance() or QApplication([])
        self.controller=appearance.install('auto')
        self.addCleanup(self.controller.apply,'auto')

    def test_auto_and_fixed(self):
        for mode,scheme,expected in [('auto',Qt.ColorScheme.Dark,True),('auto',Qt.ColorScheme.Light,False),
                                     ('dark',Qt.ColorScheme.Light,True),('white',Qt.ColorScheme.Dark,False)]:
            self.controller.apply(mode)
            self.controller.scheme_changed(scheme)
            self.assertEqual(self.controller.dark,expected)
            colors=appearance.DARK if expected else appearance.LIGHT
            self.assertEqual(self.app.palette().window().color().name(),colors[0])

    def test_preview_cancel_and_save(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'settings.json'
            path.write_text('{"app_theme":"white","hud_colors":{"wave":"#ff8822"}}')
            w=ui.MainWindow(path)
            try:
                def choose(dialog):
                    theme=next(c for c in dialog.findChildren(QComboBox) if c.accessibleName()=='アプリの配色')
                    theme.setCurrentIndex(theme.findData('dark'))
                    self.assertTrue(w.appearance.dark)
                    self.assertEqual(core.Settings.load(path).app_theme,'white')
                    return accept
                with patch.object(QDialog,'exec',choose):
                    for accept in (0,1):
                        w.edit_settings()
                        self.assertEqual(w.appearance.dark,bool(accept))
                        self.assertEqual(core.Settings.load(path).app_theme,'dark' if accept else 'white')
                        self.assertEqual(w.hud.colors['wave'],'#ff8822')
            finally:
                w.close()

    def test_legacy_and_invalid(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'settings.json'
            path.write_text('{}')
            self.assertEqual(core.Settings.load(path).app_theme,'auto')
        with self.assertRaises(ValueError):
            core.Settings(app_theme='unknown').validate()
