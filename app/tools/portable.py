"""Read-only inventory for the future portable build. Does not build or copy."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'mahjong_helper'
ASSETS = (
    'alternate_patterns.npz', 'ivory_patterns.npz', 'jade_patterns.npz',
    'visible_refs/tiles.json', 'visible_refs/tiles.png', 'visible_refs/north.png',
    'visible_refs/plum.png', 'bonus_arcade.wav', 'bonus_modern.wav',
    'bonus_pachi.wav', 'failure.wav', 'modern.wav', 'pachi.wav',
    'pair.wav', 'start.wav', 'stop.wav',
)


DEBUG_FLAGS = ('debug_mode', 'timeline_debug', 'plan_debug', 'save_failure',
               'collect_cases', 'collect_success', 'speed_details')


def initial_settings(profile):
    """Keep the play configuration, without enabling diagnostic recording."""
    data = json.loads((profile/'settings.json').read_text(encoding='utf-8-sig'))
    data.update(dict.fromkeys(DEBUG_FLAGS, False))
    return data


def resources():
    for name in ASSETS:
        path = PACKAGE / name
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
        yield path
    native = PACKAGE / 'jade_cpu.dll'
    if native.is_file():
        yield native


def registered(profile):
    settings = json.loads((profile/'settings.json').read_text(encoding='utf-8-sig'))
    for tile in settings['templates']:
        relative = Path(tile['path'])
        path = (profile / relative).resolve()
        if relative.anchor or '..' in relative.parts or not path.is_relative_to((profile/'templates').resolve()):
            raise ValueError(relative)
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
        yield path


if __name__ == '__main__':
    assets = list(resources())
    faces = list(registered(ROOT/'json'))
    print(f'assets={len(assets)}, native={any(p.suffix==".dll" for p in assets)}, templates={len(faces)}')
