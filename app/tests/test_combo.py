import unittest
import tempfile
from pathlib import Path
import wave
import numpy as np
from mahjong_helper.core import Result,Settings,Tile
from mahjong_helper.sounds import Combo,STEPS,transpose,TONES


class ComboTest(unittest.TestCase):
    def setUp(self):
        self.combo = Combo()
        self.faces = [Tile(i+1,(i*20,0,20,30),'東') for i in range(8)]
        self.image = np.full((30,160,3),245,np.uint8)
        self.blank = np.zeros_like(self.image)

    def test_batch_multiples_and_no_duplicate(self):
        for i in range(0,8,2):
            self.combo.submit(self.faces[i:i+2],self.image)
        self.assertEqual(self.combo.resolve(Result([],[]),self.blank,2),[2,4])
        self.assertEqual(self.combo.resolve(Result([],[]),self.blank,2),[])

    def test_remaining_or_failed_resets(self):
        for board,image,failed in [(Result([],[]),self.image,False),
                (Result(self.faces[:1],[]),self.blank,False),
                (Result([],[]),self.blank,True),(Result([],[]),self.blank[:-1],False)]:
            self.combo.submit(self.faces[:2],self.image)
            self.assertEqual(self.combo.resolve(Result([],[]),self.blank,2),[])
            self.combo.submit(self.faces[:2],self.image)
            self.assertEqual(self.combo.resolve(board,image,2,failed),[])
            self.assertEqual(self.combo.count,0)

    def test_settings(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'prefs.json'
            s=Settings(pair_tone='modern',combo_tone='arcade',combo_every=3,rising_pitch=False)
            s.save(path)
            self.assertEqual(Settings.load(path),s)
        for bad in [Settings(combo_every=0),Settings(pair_tone='other')]:
            with self.assertRaises(ValueError):
                bad.validate()

    def test_audio_variants(self):
        folder=Path(__file__).parents[1]/'mahjong_helper'
        with tempfile.TemporaryDirectory() as d:
            for tone in TONES:
                src=folder/('pair.wav' if tone=='arcade' else tone+'.wav')
                with wave.open(str(folder/('bonus_'+tone+'.wav'))) as f:
                    self.assertGreater(f.getnframes(),15000)
                target=Path(d)/'out.wav'
                with wave.open(str(src)) as f:
                    n=f.getnframes()
                for step in STEPS[1:]:
                    transpose(src,target,step)
                    with wave.open(str(target)) as f:
                        self.assertAlmostEqual(f.getnframes(),n/2**(step/12),delta=1)
                        self.assertTrue(any(f.readframes(500)))
