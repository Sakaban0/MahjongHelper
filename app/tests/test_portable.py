from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import sys

from mahjong_helper import paths
from mahjong_helper.__main__ import main
from mahjong_helper.core import Settings
from tools.portable import resources


class PortableTests(TestCase):
    def test_frozen_location(self):
        with TemporaryDirectory() as tmp:
            app = Path(tmp).resolve() / 'テスト アプリ'
            with patch.object(sys,'frozen',True,create=True), patch.object(sys,'executable',str(app/'helper.exe')), patch.object(sys,'argv',['helper']), patch('mahjong_helper.__main__.import_bundled_tiles',side_effect=SystemExit) as load:
                with self.assertRaises(SystemExit):
                    main()
                profile = app/'json'/'settings.json'
                load.assert_called_once_with(profile)
                Settings().save(profile)
                self.assertEqual(paths.display_path(profile),str(paths.PROFILE))
                self.assertEqual(paths.debug_dir(profile.parent),app/'debug')

    def test_runtime_assets(self):
        names = {p.name for p in resources()}
        self.assertIn('start.wav',names)
        self.assertIn('jade_patterns.npz',names)
