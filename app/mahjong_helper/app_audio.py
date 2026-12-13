"""Isolated Windows process loopback reader. Outputs PCM only to the parent pipe."""
import ctypes as c
import struct
import sys
import threading
import time
import uuid

P, U, H = c.c_void_p, c.c_uint32, c.c_int32
ref = c.byref


def check(hr):
    if hr < 0:
        raise OSError(hex(hr & 0xffffffff))


def call(obj, slot, types=(), *args):
    address = c.cast(obj,c.POINTER(c.POINTER(P)))[0][slot]
    check(c.WINFUNCTYPE(H,P,*types)(address)(obj,*args))


def guid(value):
    return uuid.UUID(value).bytes_le


def capture(pid):
    check(c.windll.ole32.CoInitializeEx(None,0))
    done = threading.Event()
    client, status = P(), H(-1)
    supported = {guid(i) for i in (
        '00000000-0000-0000-c000-000000000046',
        '94ea2b94-e9cc-49e0-c0ff-ee64ca8f5b90',
        '41d949ab-9862-444a-80f6-c261334da5eb')}

    @c.WINFUNCTYPE(H,P,P,c.POINTER(P))
    def query(this,iid,out):
        ok = c.string_at(iid,16) in supported
        out[0] = this if ok else None
        return 0 if ok else -2147467262

    # One activation per helper process. Keep the callback alive throughout.
    @c.WINFUNCTYPE(U,P)
    def keep(this):
        return 1

    @c.WINFUNCTYPE(H,P,P)
    def complete(this,op):
        try:
            call(op,3,(P,P),ref(status),ref(client))
        finally:
            done.set()
        return 0

    table = (P*4)(*(c.cast(fn,P) for fn in (query,keep,keep,complete)))
    handler = P(c.addressof(table))
    params = (U*3)(1,pid,0)
    blob = struct.pack('@H6xIP',65,c.sizeof(params),c.addressof(params))
    op = P()
    activate = c.windll.mmdevapi.ActivateAudioInterfaceAsync
    activate.argtypes = [c.c_wchar_p,P,P,P,P]
    check(activate(r'VAD\Process_Loopback',guid('1cb9ad4c-dbfa-4c32-b178-c2f568a703b2'),
                   blob,ref(handler),ref(op)))
    if not done.wait(4):
        raise TimeoutError()
    check(status.value)
    fmt = struct.pack('<HHIIHHH',1,2,44100,176400,4,16,0)
    call(client,3,(U,U,c.c_int64,c.c_int64,P,P),0,0x80020000,2000000,0,fmt,None)
    reader = P()
    call(client,14,(P,P),guid('c8adbd64-e71e-48a0-a4de-185c395cd317'),ref(reader))
    call(client,10)
    data,frames,flags = P(),U(),U()
    while True:
        call(reader,3,(P,P,P,P,P),ref(data),ref(frames),ref(flags),None,None)
        if not frames.value:
            time.sleep(.008)
            continue
        n = frames.value*4
        block = bytes(n) if flags.value & 2 else c.string_at(data,n)
        call(reader,4,(U,),frames.value)
        sys.stdout.buffer.write(block)
        sys.stdout.buffer.flush()


def run_worker(pid):
    import os
    def parent_guard():
        # EOF if the helper exits unexpectedly.
        os.read(0,1)
        os._exit(0)
    threading.Thread(target=parent_guard,daemon=True).start()
    capture(pid)


if __name__=='__main__':
    run_worker(int(sys.argv[1]))
