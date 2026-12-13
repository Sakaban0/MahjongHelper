"""Non-blocking Windows directory notifications for the live template cache."""
import ctypes as C
from ctypes import wintypes as W
import os
import time

if os.name == 'nt':
    _kernel = C.WinDLL('kernel32', use_last_error=True)
    _open = _kernel.FindFirstChangeNotificationW
    _open.argtypes = (W.LPCWSTR, W.BOOL, W.DWORD)
    _open.restype = W.HANDLE
    _wait = _kernel.WaitForSingleObject
    _wait.argtypes = (W.HANDLE, W.DWORD)
    _wait.restype = W.DWORD
    _close = _kernel.FindCloseChangeNotification
    _close.argtypes = (W.HANDLE,)
    _close.restype = W.BOOL


class TemplateWatch:
    """Single-use notification handles. If unavailable, always recheck files."""
    def __init__(self, directories):
        self.handles = []
        self.until = time.monotonic()+5.
        if os.name != 'nt' or not 0 < len(directories) <= 16:
            return
        for path in directories:
            # File name, size, last write and creation time.
            handle = _open(str(path),False,0x01|0x08|0x10|0x40)
            if not handle or handle == C.c_void_p(-1).value:
                self.close()
                return
            self.handles.append(handle)

    def unchanged(self):
        # Periodic refresh also covers redirected and replaced directories.
        return (bool(self.handles) and time.monotonic()<self.until and
                all(_wait(h,0)==258 for h in self.handles))  # WAIT_TIMEOUT

    def close(self):
        while self.handles:
            _close(self.handles.pop())

    def __del__(self):
        self.close()
