"""Windowed entry point. The audio subprocess uses redirected pipes only."""
import os
import sys


def worker(pid):
    import ctypes
    import msvcrt
    from mahjong_helper.app_audio import run_worker
    get = ctypes.windll.kernel32.GetStdHandle
    get.restype = ctypes.c_void_p
    if sys.stdout is None:
        import io
        sys.stdout = io.TextIOWrapper(os.fdopen(msvcrt.open_osfhandle(get(-11), os.O_WRONLY | os.O_BINARY), 'wb'))
    if sys.stdin is None:
        fd = msvcrt.open_osfhandle(get(-10), os.O_RDONLY | os.O_BINARY)
        if fd != 0:
            os.dup2(fd, 0)
    run_worker(pid)


def smoke():
    import tempfile
    from pathlib import Path
    from PySide6.QtWidgets import QApplication
    from PySide6.QtMultimedia import QSoundEffect
    from windows_capture import WindowsCapture
    import pyaudiowpatch
    from mahjong_helper.ui import MainWindow
    from mahjong_helper.paths import app_dir, PROFILE
    from mahjong_helper.core import Settings, Recognizer
    app = QApplication([])
    profile = app_dir()/PROFILE
    cfg = Settings.load(profile)
    Recognizer(cfg,profile.parent)
    with tempfile.TemporaryDirectory() as tmp:
        window = MainWindow(Path(tmp)/'settings.json')
        window.show()
        app.processEvents()
        assert not window.grab().isNull()
        window.close()


if __name__ == '__main__':
    if sys.argv[1:2] == ['--audio-worker']:
        worker(int(sys.argv[2]))
    elif sys.argv[1:] == ['--self-test']:
        smoke()
    else:
        from mahjong_helper.__main__ import main
        main()
