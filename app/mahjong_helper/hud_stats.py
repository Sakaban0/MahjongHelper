"""Display-only statistics. Nothing here authorizes a click."""
from collections import deque
import ctypes as c
import os
import time


def system_sample():
    if os.name != 'nt':
        return None, None
    idle, kernel, user = (c.c_uint64() for _ in range(3))
    ticks = None
    if c.windll.kernel32.GetSystemTimes(c.byref(idle),c.byref(kernel),c.byref(user)):
        ticks = idle.value, kernel.value+user.value
    class Counters(c.Structure):
        _fields_ = [('size',c.c_uint),('faults',c.c_uint),('peak',c.c_size_t),
                    ('working',c.c_size_t),('rest',c.c_size_t*6)]
    data = Counters()
    data.size = c.sizeof(data)
    ok = c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1),c.byref(data),data.size)
    return ticks, data.working/1048576 if ok else None


class Stats:
    def __init__(self):
        self.previous = None
        self.cpu = deque(maxlen=30)
        self.ram = self.scan = None
        self.system = False
        self.grid = [0]*96
        self.last = None
        self.pending = deque(maxlen=64)
        self.times = deque(maxlen=10)
        self.remaining = None
        self.last_count = None
        self.was_empty = False
        self.start = None
        self.duration = None

    def sample(self,system):
        now = time.monotonic()
        if self.system != system:
            self.system = system
            self.previous = None
            self.cpu.clear()
        if self.previous and now-self.previous[0]<1:
            return
        ticks,self.ram = system_sample()
        used = time.process_time()
        if self.previous:
            then,old,base = self.previous
            if not system:
                self.cpu.append(min(1,(used-old)/(now-then)/(os.cpu_count() or 1)))
            elif ticks and base and ticks[1]>base[1]:
                self.cpu.append(max(0,min(1,1-(ticks[0]-base[0])/(ticks[1]-base[1]))))
        self.previous = now,used,ticks

    def submit(self,faces,shape,automatic,now):
        self.pending.append((faces,shape[:2],automatic,now))

    def confirm(self,entry):
        faces,(h,w),automatic,now = entry
        for face in faces:
            if face.visual.get('stock'):
                continue
            x,y,a,b = face.rect
            col = min(11,max(0,int(12*(x+a/2)/w)))
            row = min(7,max(0,int(8*(y+b/2)/h)))
            if self.last_count is not None:
                self.last_count = max(0,self.last_count-1)
            self.grid[12*row+col] += 1
            self.last = (12*row+col,time.monotonic())
        if automatic and self.start is not None and now>=self.start:
            self.times = deque(sorted((*self.times,now)),maxlen=10)
        if self.remaining is not None:
            self.remaining = max(0,self.remaining-1)

    def resolve(self,tiles,failed,match):
        # A level transition can skip the empty frame entirely.
        count = sum(not t.visual.get('stock') for t in tiles)
        refill = self.last_count is not None and self.last_count <= 8 and count >= max(12, self.last_count*3)
        if count and (self.was_empty or refill):
            self.grid = [0]*96
            self.last = self.duration = None
            self.times.clear()
            self.pending.clear()
        if not failed:
            for entry in self.pending:
                if not any(match(t,f) for t in tiles for f in entry[0]):
                    self.confirm(entry)
        self.pending.clear()
        if count:
            self.last_count = count
        self.remaining = (len(tiles)+1)//2
        if not tiles and self.start is not None and self.duration is None and self.times:
            self.duration = time.monotonic()-self.start
        self.was_empty = not tiles

    def speed(self,now):
        if self.start is None or len(self.times)<2:
            return None
        return (len(self.times)-1)/max(.05,max(now,self.times[-1])-self.times[0])
