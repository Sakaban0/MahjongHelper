"""Keep writable data beside the launcher, independent of cwd and extraction."""
from pathlib import Path
import os
import sys


def app_dir():
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


PROFILE = Path('json') / 'settings.json'


def display_path(path):
    try:
        return os.path.relpath(path, app_dir())
    except ValueError:  # Custom --config on a different Windows drive
        return str(path)


def debug_dir(base):
    app = app_dir()
    if base == app / 'json':
        return (app if getattr(sys, 'frozen', False) else app.parent) / 'debug'
    return base / 'debug'
