#!/usr/bin/env python3
"""Package a split build (XBE_SPLIT_IMAGE) for players: the executable, module-kit/, and the compiler and
linker that build the game module from the player's disc on first start. Nothing of the game goes in: the
executable holds no recompiled code and the kit holds only the SDK's headers, the config and the recompiler.

  package_split.py --build out/build/dist --exe NCAA2004 --clang <clang> --lld <ld.lld or lld-link.exe>
                   --llvm-license <LLVM LICENSE.TXT> --out NCAA2004-linux-x64.tar.gz [--add README.md ...]

The archive (.tar.gz or .zip, by --out's name) holds one folder named after the executable:
  <exe>, any .dll beside it (Windows), module-kit/, toolchain/bin/clang[.exe] and ld.lld or lld-link.exe,
  toolchain/LICENSE.TXT, an empty assets/ for the game, and the --add files.
module-kit/toolchain.txt is rewritten to use toolchain/bin/clang, a path relative to the executable.
"""
import argparse
import os
import shutil
import stat
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", required=True, type=Path, help="the folder with the executable and module-kit/")
    ap.add_argument("--exe", required=True, help="the executable's name, without .exe")
    ap.add_argument("--clang", required=True, type=Path, help="a clang binary (any of its names)")
    ap.add_argument("--lld", required=True, type=Path, help="lld: ld.lld on Linux, lld-link.exe on Windows")
    ap.add_argument("--llvm-license", required=True, type=Path, help="LLVM's LICENSE.TXT")
    ap.add_argument("--add", nargs="*", default=[], type=Path, help="more files for the folder's top")
    ap.add_argument("--out", required=True, type=Path, help="the archive: .tar.gz or .zip")
    a = ap.parse_args()

    windows = (a.build / f"{a.exe}.exe").exists()
    exe = a.build / (f"{a.exe}.exe" if windows else a.exe)
    kit = a.build / "module-kit"
    for p in (exe, kit / "toolchain.txt", a.clang, a.lld, a.llvm_license, *a.add):
        if not p.exists():
            print(f"package_split: {p} is missing", file=sys.stderr)
            return 1
    old = (kit / "toolchain.txt").read_text().splitlines()
    cpu = old[1] if len(old) > 1 else ""

    with tempfile.TemporaryDirectory() as tmp:
        top = Path(tmp) / a.exe
        top.mkdir()
        shutil.copy2(exe, top / exe.name)
        if windows:
            for dll in a.build.glob("*.dll"):
                shutil.copy2(dll, top / dll.name)
        shutil.copytree(kit, top / "module-kit")
        bin_dir = top / "toolchain" / "bin"
        bin_dir.mkdir(parents=True)
        clang = "clang.exe" if windows else "clang"
        lld = "lld-link.exe" if windows else "ld.lld"
        # the real files, not links: an archive keeps no links on Windows, and clang finds lld beside itself
        shutil.copyfile(a.clang.resolve(), bin_dir / clang)
        shutil.copyfile(a.lld.resolve(), bin_dir / lld)
        for f in (bin_dir / clang, bin_dir / lld):
            f.chmod(f.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        shutil.copy2(a.llvm_license, top / "toolchain" / "LICENSE.TXT")
        (top / "module-kit" / "toolchain.txt").write_text(f"toolchain/bin/{clang}\n{cpu}\n-fuse-ld=lld\n")
        (top / "assets").mkdir()
        for f in a.add:
            shutil.copy2(f, top / f.name)

        a.out.parent.mkdir(parents=True, exist_ok=True)
        if a.out.name.endswith(".zip"):
            with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                for root, dirs, files in os.walk(top.parent):
                    for d in dirs:
                        p = Path(root) / d
                        z.write(p, p.relative_to(top.parent))
                    for f in files:
                        p = Path(root) / f
                        z.write(p, p.relative_to(top.parent))
        else:
            with tarfile.open(a.out, "w:gz", compresslevel=9) as t:
                t.add(top, arcname=a.exe)
    print(f"package_split: {a.out} ({a.out.stat().st_size >> 20} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
