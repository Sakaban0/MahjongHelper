from pathlib import Path
from PySide6.QtCore import QUrl, QTemporaryDir
import wave
import numpy as np

TONES = {'pachi':'パチンコ風', 'modern':'モダン', 'arcade':'アーケード'}
STEPS = (0,2,4,5,7,9,11,12)


def transpose(source, target, step):
    with wave.open(str(source),'rb') as wav:
        rate = wav.getframerate()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2')
    pos = np.arange(0,len(samples),2**(step/12))
    shifted = np.interp(pos,np.arange(len(samples)),samples)
    with wave.open(str(target),'wb') as out:
        out.setparams((1,2,rate,0,'NONE',''))
        out.writeframes(shifted.astype('<i2').tobytes())


class Combo:
    """Track auto submissions separately from the queue and click controls."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.count = 0
        self.pending = []
        self.shape = None

    def submit(self, faces, image):
        if self.shape != image.shape or len(self.pending)>=100:
            self.reset()
        self.shape = image.shape
        patches = []
        for face in faces:
            x,y,w,h = map(round,face.rect)
            patches.append((face,image[y:y+h,x:x+w].copy()))
        self.pending.append(patches)

    def resolve(self, board, image, interval, failed=False):
        from .core import same_face_detail
        if failed or self.shape != image.shape:
            self.reset()
            return []
        milestones = []
        for pair in self.pending:
            for face,before in pair:
                x,y,w,h = map(round,face.rect)
                if (not before.size or same_face_detail(before,image[y:y+h,x:x+w]) or
                        any(t.pattern==face.pattern and abs(t.rect[0]-x)<.3*w and
                            abs(t.rect[1]-y)<.3*h for t in board.tiles)):
                    self.count = 0
                    break
            else:
                self.count += 1
                if self.count % interval == 0:
                    milestones.append(self.count)
        self.pending.clear()
        return milestones


class Sounds:
    def __init__(self, parent):
        self.effects = {}
        self.error = ''
        try:
            from PySide6.QtMultimedia import QSoundEffect
            self.temp = QTemporaryDir()
            for key in ('pair','start','stop','failure','pachi','modern','bonus_pachi','bonus_modern','bonus_arcade'):
                effect = QSoundEffect(parent)
                effect.setSource(QUrl.fromLocalFile(str(Path(__file__).with_name(key+'.wav'))))
                self.effects[key] = effect
            if self.temp.isValid():
                for key in ('pair','pachi','modern'):
                    for step in STEPS[1:]:
                        path = Path(self.temp.path()) / f'{key}-{step}.wav'
                        transpose(Path(__file__).with_name(key+'.wav'),path,step)
                        effect = QSoundEffect(parent)
                        effect.setSource(QUrl.fromLocalFile(str(path)))
                        self.effects[key,step] = effect
        except (ImportError, RuntimeError, OSError) as exc:
            self.error = str(exc)

    def play(self, key, volume, tone='pachi', level=0):
        if key == 'combo':
            key = 'bonus_'+tone
        elif key == 'pair':
            key = 'pair' if tone=='arcade' else tone
        step = STEPS[min(level,len(STEPS)-1)]
        effect = self.effects.get((key,step),self.effects.get(key))
        if not effect or not volume:
            return
        effect.setVolume(volume/100)
        effect.play()
