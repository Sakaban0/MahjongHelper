"""Package the portable executable as a per-user Windows Installer setup (Python 3.12)."""
import hashlib
import msilib as m
from msilib import schema, sequence
from pathlib import Path
import os
import subprocess
import tempfile
import uuid
import shutil

from mahjong_helper import __version__
from .portable import ROOT, registered
from mahjong_helper.core import Settings

FAMILY = uuid.UUID("6a2264b4-546c-4f76-a321-cc33707847ed")


def guid(name):
    return "{" + str(uuid.uuid5(FAMILY, name)).upper() + "}"


def main():
    portable = ROOT/'dist'/f'MahjongHelper-{__version__}'
    if not portable.exists():
        from .build_desktop import build
        build()
    exe = portable/'MahjongHelper.exe'
    if not exe.is_file():
        raise FileNotFoundError(exe)
    out = ROOT / "dist"
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        source = work / "source"
        # Keep the old app/json location across major upgrades.
        app = source/'app'
        shutil.copytree(portable/'_internal',app/'_internal')
        shutil.copy2(exe,app/exe.name)
        profile = portable/'json'
        for face in set(registered(profile)):
            target = app/'json'/face.relative_to(profile)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(face,target)
        (app/'json').mkdir(exist_ok=True)
        Settings(templates=Settings.load(profile/'settings.json').templates).save(app/'json/settings.json')
        files = sorted(p for p in source.rglob("*") if p.is_file())
        digest = hashlib.sha256()
        for file in files:
            digest.update(file.relative_to(source).as_posix().encode())
            digest.update(hashlib.sha256(file.read_bytes()).digest())
        msi = work / "MahjongHelper.msi"
        db = m.init_database(str(msi), schema, "Mahjong Helper", guid(digest.hexdigest()),
                             __version__, "Mahjong Helper")
        summary = db.GetSummaryInformation(1)
        summary.SetProperty(m.PID_WORDCOUNT, 10)  # compressed, per-user privileges
        summary.Persist()
        del summary
        m.add_tables(db, sequence)
        m.add_data(db, "Property", [("UpgradeCode",guid("family")),("SecureCustomProperties","OLDHELPER")])
        m.add_data(db, "Upgrade", [(guid("family"),None,__version__,None,512,None,"OLDHELPER")])
        cab = m.CAB("payload")
        feature = m.Feature(db,"Helper","Mahjong Helper",None,1)
        base = m.Directory(db,cab,None,str(source),"TARGETDIR","SourceDir")
        local = m.Directory(db,cab,base,".","LocalAppDataFolder",".")
        dest = m.Directory(db,cab,local,".","APPDIR","MahjongHelper")
        dirs = {source:dest}
        for i,folder in enumerate(sorted(p for p in source.rglob("*") if p.is_dir())):
            parent = dirs[folder.parent]
            dirs[folder] = m.Directory(db,cab,parent,folder.name,"D"+str(i),parent.make_short(folder.name)+"|"+folder.name)
        for i,file in enumerate(files):
            directory = dirs[file.parent]
            component = "C"+str(i)
            # Preserve user settings and registered images during upgrade and uninstall.
            attributes = 0x90 if file.is_relative_to(source / "app" / "json") else 0
            directory.start_component(component,feature,attributes,file.name,guid(file.relative_to(source).as_posix()))
            key = directory.add_file(file.name,src=str(file))
            if file == app/exe.name:
                m.add_data(db,"Directory",[("ProgramMenuFolder","TARGETDIR",".")])
                m.add_data(db,"Shortcut",[("Launch","ProgramMenuFolder","MJHELPER|Mahjong Helper",component,
                                            "[#"+key+"]",None,None,None,None,None,1,dirs[app].logical)])
        cab.commit(db)
        db.Close()
        setup = work / f"MahjongHelper-Setup-{__version__}.exe"
        compiler = Path(os.environ["WINDIR"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        version = work/'Version.cs'
        version.write_text(f'[assembly: System.Reflection.AssemblyFileVersion("{__version__}.0")]')
        subprocess.run([str(compiler),"/nologo","/codepage:65001","/target:winexe","/platform:x64","/reference:System.Windows.Forms.dll",
                        "/resource:"+str(msi)+",payload","/out:"+str(setup),
                        str(version),str(ROOT/"tools/SetupLauncher.cs")],check=True)
        shutil.copy2(setup,out/setup.name)
        print(out/setup.name)


if __name__ == "__main__":
    main()
