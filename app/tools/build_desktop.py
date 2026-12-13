"""Run from app with python -m tools.build_desktop. Never overwrite user profiles."""
from pathlib import Path
import shutil
import subprocess
import sys
from mahjong_helper import __version__
from tools.portable import ROOT, resources, registered


def build():
    name = 'MahjongHelper'
    work = ROOT/'build'/'desktop'
    output = ROOT/'dist'/f'{name}-{__version__}'
    if output.exists():
        raise FileExistsError(output)
    work.mkdir(parents=True,exist_ok=True)
    profile = ROOT/'json'
    faces = set(registered(profile))
    version = tuple(map(int,__version__.split('.'))) + (0,)
    info = work/'version.txt'
    info.write_text(f"""VSVersionInfo(ffi=FixedFileInfo(filevers={version},prodvers={version},fileType=1),
kids=[StringFileInfo([StringTable('040904B0',[StringStruct('ProductName','Mahjong Helper'),
StringStruct('FileDescription','Mahjong Helper'),StringStruct('FileVersion','{__version__}'),
StringStruct('ProductVersion','{__version__}')])]),VarFileInfo([VarStruct('Translation',[1033,1200])])])""")
    args = [sys.executable,'-m','PyInstaller','--onedir','--windowed','--noupx','--noconfirm',
            '--name',name,'--version-file',str(info),'--paths',str(ROOT),'--specpath',str(work),
            '--workpath',str(work/'obj'),'--distpath',str(work/'stage')]
    for asset in resources():
        args += ['--add-binary' if asset.suffix=='.dll' else '--add-data',
                 f'{asset}:{asset.parent.relative_to(ROOT)}']
    subprocess.run(args+[str(ROOT/'tools'/'desktop_entry.py')],cwd=ROOT,check=True)
    stage = work/'stage'/name
    for src in [profile/'settings.json',*sorted(faces),*profile.glob('user-presets.json'),*profile.glob('profiles/*.json')]:
        dest = stage/src.relative_to(ROOT)
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(src,dest)
    output.parent.mkdir(exist_ok=True)
    stage.rename(output)
    print(output)


if __name__ == '__main__':
    build()
