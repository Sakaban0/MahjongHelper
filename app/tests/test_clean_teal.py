from pathlib import Path
import unittest

from mahjong_helper.core import Recognizer, Settings, read_image


class CleanBoardTests(unittest.TestCase):
    def test_front_six_is_recovered_without_templates_or_colour_hints(self):
        path = Path(__file__).parent/'fixtures'/'clean_teal.png'
        image = read_image(path)
        settings = Settings(tile_width=48, tile_height=68, auto_register=True)
        result = Recognizer(settings, path.parent).analyze(image)

        def at(x, y):
            return next(t for t in result.tiles if
                        t.rect[0] <= x < t.rect[0]+t.rect[2] and t.rect[1] <= y < t.rect[1]+t.rect[3])

        front, lower = at(342,213), at(186,391)
        self.assertIsNotNone(front.pattern)
        self.assertEqual(front.pattern, lower.pattern)
        self.assertTrue(front.visual['right_cast_shadow'])
        self.assertNotEqual(at(190,40).state, '取れる')  # top row, both sides occupied
