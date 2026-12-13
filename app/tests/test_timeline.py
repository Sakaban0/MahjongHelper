from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import numpy as np
from mahjong_helper.timeline import Timeline, export
from mahjong_helper.core import Settings, Result, Tile
from mahjong_helper.scoring import records


class TimelineTests(unittest.TestCase):
    def test_limits_and_freeze(self):
        s = Settings()
        im = np.zeros((40,60,3),np.uint8)
        log = Timeline(max_bytes=2*im.nbytes)
        for i in range(4):
            log.add(im,None,s)
        self.assertEqual(len(log.frames),2)
        self.assertEqual(log.dropped,2)
        with patch('mahjong_helper.timeline.time.monotonic',return_value=log.frames[-1][1]+12):
            log.add(im,None,s)
        self.assertEqual(len(log.frames),1)
        snapshot = log.snapshot(s)
        log.clear()
        self.assertEqual(len(snapshot[0]),1)
        self.assertFalse(log.frames)

    def test_viewer_and_snapshot(self):
        s = Settings()
        im = np.zeros((40,60,3),np.uint8)
        log = Timeline()
        tile = Tile(1,(0,0,20,30),'東')
        r = Result([tile],[])
        log.add(im,r,s)
        log.submitted([tile])
        tile.pattern = '西'
        newer = im.copy()
        newer[5:7,12:16]=255
        log.add(newer,r,s)
        log.note('予約解除',reason='</script>')
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/'timeline1'
            export(dest,log.snapshot(s),1)
            data=json.loads((dest/'timeline.json').read_text(encoding='utf8'))
            frame=json.loads((dest/'frame1.json').read_text(encoding='utf8'))
            self.assertEqual(frame['tiles'][0]['pattern'],'東')
            self.assertEqual(data['frames'][1]['change'],[12,5,4,2])
            self.assertEqual(data['events'][-2]['remaining'],[[]])
            self.assertEqual((dest/'index.html').read_text(encoding='utf8').count('</script>'),1)
            self.assertFalse(records(dest))
