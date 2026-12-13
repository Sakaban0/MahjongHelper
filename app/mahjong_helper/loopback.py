"""Selected Windows playback only. No microphone fallback or audio files."""
import ctypes as c
from pathlib import Path
import subprocess
import sys
import threading
import time
import numpy as np


SILENCE = ((0.,)*120,(0.,)*24,0.)


def applications():
    from .capture import list_windows
    if sys.getwindowsversion().build<20348:
        return {}
    class Entry(c.Structure):
        _fields_ = [('size',c.c_uint),('usage',c.c_uint),('pid',c.c_uint),
                    ('heap',c.c_size_t),('module',c.c_uint),('threads',c.c_uint),
                    ('parent',c.c_uint),('priority',c.c_long),('flags',c.c_uint),
                    ('name',c.c_wchar*260)]
    k = c.WinDLL('kernel32')
    k.CreateToolhelp32Snapshot.restype = c.c_void_p
    snapshot = c.c_void_p(k.CreateToolhelp32Snapshot(2,0))
    if snapshot.value==c.c_void_p(-1).value:
        return {}
    names = {}
    try:
        entry = Entry()
        entry.size = c.sizeof(entry)
        ok = k.Process32FirstW(snapshot,c.byref(entry))
        while ok:
            names[entry.pid] = entry.name
            ok = k.Process32NextW(snapshot,c.byref(entry))
    finally:
        k.CloseHandle(snapshot)
    apps = {}
    for hwnd,_ in list_windows():
        pid = c.c_ulong()
        c.windll.user32.GetWindowThreadProcessId(c.c_void_p(hwnd),c.byref(pid))
        if pid.value in names:
            apps.setdefault(names[pid.value],pid.value)
    return apps


def outputs():
    import pyaudiowpatch as pa
    with pa.PyAudio() as engine:
        return list(dict.fromkeys(d['name'] for d in engine.get_loopback_device_info_generator()
                                  if d.get('isLoopbackDevice') and d['maxInputChannels']))


def analyse(samples,rate):
    peak = np.abs(samples).max(axis=1)
    if len(peak)<120 or peak.max()<.0001:
        return SILENCE

    fft = np.abs(np.fft.rfft(samples*np.hanning(len(samples))[:,None],axis=0)).max(axis=1)/len(samples)
    edges = np.geomspace(30,min(18000,rate/2),25)*len(samples)/rate
    bins = np.clip(np.maximum.accumulate(np.round(edges).astype(int)),1,len(fft)-1)
    bands = np.array([fft[i:max(i+1,j)].max() for i,j in zip(bins,bins[1:])])
    db = 20*np.log10(bands+1e-8)
    # Mirror bass to treble around the dial. Limit gain for quiet sources.
    level = np.clip((db+min(74, max(49, 38-db.max())))/42,0,1)
    arc = np.interp(np.linspace(0,23,61),np.arange(24),level)
    return (np.r_[arc,arc[-2:0:-1]].tolist(),level.tolist(),
            min(1.,float(np.sqrt(np.mean(samples**2)))*4))


class Output:
    def __init__(self):
        self.source = ''
        self.worker = None
        self.quit = threading.Event()
        self.latest = (0,SILENCE)
        self.error = ''
        self.retry = 0

    def update(self,enabled,source=''):
        if source!=self.source:
            self.quit.set()
            self.source = source
            self.error = ''
            self.latest = (0,SILENCE)
            self.retry = 0
        if not enabled:
            self.quit.set()
            self.latest = (0,SILENCE)
            return SILENCE
        now = time.monotonic()
        if (not self.worker or not self.worker.is_alive()) and now>=self.retry:
            self.quit = threading.Event()
            self.worker = threading.Thread(target=self.run,args=(self.quit,source),daemon=True)
            self.worker.start()
        stamp,values = self.latest
        return values if now-stamp<.2 else SILENCE

    def read_app(self,stop,name):
        pid = applications().get(name)
        if not pid:
            raise RuntimeError('選択したアプリが開いていません')
        reader_arg = '--audio-worker' if getattr(sys,'frozen',False) else str(Path(__file__).with_name('app_audio.py'))
        with subprocess.Popen([sys.executable,reader_arg,str(pid)],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW) as child:
            try:
                # The reader may block on a silent device. Stop it independently.
                def end_reader():
                    while child.poll() is None:
                        if stop.wait(.1):
                            child.terminate()
                            return
                threading.Thread(target=end_reader,daemon=True).start()
                while not stop.is_set():
                    raw = child.stdout.read(8192)
                    if len(raw)!=8192:
                        raise RuntimeError('アプリの再生音を取得できません')
                    block = np.frombuffer(raw,'<i2').reshape(-1,2).astype(np.float32)/32768
                    if not stop.is_set():
                        self.error = ''
                        self.latest = time.monotonic(),analyse(block,44100)
            finally:
                if child.poll() is None:
                    child.terminate()

    def run(self,stop,source):
        try:
            if source.startswith("app:"):
                return self.read_app(stop,source[4:])
            import pyaudiowpatch as pa
            with pa.PyAudio() as engine:
                info = (next((d for d in engine.get_loopback_device_info_generator()
                              if d['name']==source),{}) if source else engine.get_default_wasapi_loopback())
                if not info.get('isLoopbackDevice') or not info['maxInputChannels']:
                    raise RuntimeError('再生出力を取得できません')
                channels,rate = int(info['maxInputChannels']),int(info['defaultSampleRate'])
                stream = engine.open(format=pa.paFloat32,channels=channels,rate=rate,input=True,
                                     input_device_index=info['index'],frames_per_buffer=2048)
                try:
                    self.error = ''
                    while not stop.wait(.016):
                        count = stream.get_read_available()
                        if count<2048:
                            continue
                        raw = stream.read(min(count,rate),exception_on_overflow=False)
                        block = np.frombuffer(raw,np.float32).reshape(-1,channels)[-2048:]
                        values = analyse(block,rate)
                        if not stop.is_set():
                            self.latest = time.monotonic(),values
                finally:
                    stream.close()
        except Exception as exc:
            if stop.is_set():
                return
            self.error = str(exc)
            self.retry = time.monotonic()+10

    def close(self):
        self.quit.set()
        if self.worker:
            self.worker.join(timeout=1)
