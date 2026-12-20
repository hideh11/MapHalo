"""Start.bat entry point. Only install the pinned CPython 3.12 x64 wheels locally."""

from __future__ import annotations

import hashlib
import os
import runpy
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
WHEELS = (
    (
        "numpy-2.2.6-cp312-cp312-win_amd64.whl",
        "36/fa/8c9210162ca1b88529ab76b41ba02d433fd54fecaf6feb70ef9f124683f1",
        "c1f9540be57940698ed329904db803cf7a402f3fc200bfe599334c9bd84a40b2",
    ),
    (
        "opencv_python_headless-4.12.0.88-cp37-abi3-win_amd64.whl",
        "f2/35/0858e9e71b36948eafbc5e835874b63e515179dc3b742cbe3d76bc683439",
        "86b413bdd6c6bf497832e346cd5371995de148e579b9774f8eba686dee3f5528",
    ),
    (
        "shiboken6-6.10.3-cp39-abi3-win_amd64.whl",
        "fa/6a/488cf05549e3888dff5424e7713e29e45955c14f2041bf99f3f493b1acc8",
        "38261c88e87a1c32d1302b642b755470d2369c78af3c7d7d9e95d631f79b556c",
    ),
    (
        "pyside6_essentials-6.10.3-cp39-abi3-win_amd64.whl",
        "bf/11/7cfcfc74213b8e33aecef6fa05dcedf45e65385155f07486a514a9777b0d",
        "051a70e2df79cf1c012a208ad82a98e8de23ca7fe3b0f3344d07152d15705b59",
    ),
)
LIB = ROOT / ".runtime" / ("lib-" + hashlib.sha256(repr(WHEELS).encode()).hexdigest()[:12])


def fetch(path: Path, folder: str, digest: str) -> None:
    sha = hashlib.sha256()
    url = f"https://files.pythonhosted.org/packages/{folder}/{path.name}"
    with urlopen(url, timeout=100) as response, path.open("wb") as out:
        while chunk := response.read(1024 * 1024):
            sha.update(chunk)
            out.write(chunk)
    if sha.hexdigest() != digest:
        raise ValueError(f"SHA-256 불일치. 설치를 중단했습니다. {path.name}")


def prepare() -> None:
    if LIB.is_dir():
        return
    LIB.parent.mkdir(parents=True, exist_ok=True)
    # Publish the complete set in one rename, never a partially extracted folder.
    with tempfile.TemporaryDirectory(dir=LIB.parent) as staging:
        target = Path(staging) / "lib"
        target.mkdir()
        for number, (filename, folder, digest) in enumerate(WHEELS, 2):
            print(f"[{number}/5] {filename}", flush=True)
            wheel = Path(staging) / filename
            fetch(wheel, folder, digest)
            with ZipFile(wheel) as archive:
                archive.extractall(target)
            wheel.unlink()
        target.rename(LIB)


def main() -> None:
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
        raise SystemExit("Windows x64에서 Start.bat로 실행해 주세요.")
    prepare()
    if not (LIB / "PySide6/plugins/platforms/qwindows.dll").is_file():
        raise FileNotFoundError("Qt Windows 플러그인이 없습니다. .runtime을 다시 설치하세요.")

    # Embedded Python ignores PYTHONPATH and does not automatically include this folder.
    sys.path.extend((str(LIB), str(ROOT)))
    plugins = LIB / "PySide6" / "plugins"
    os.environ["QT_PLUGIN_PATH"] = str(plugins)
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(plugins / "platforms")
    os.environ["QT_QPA_PLATFORM"] = "windows"
    with os.add_dll_directory(str(LIB / "PySide6")), os.add_dll_directory(str(LIB / "shiboken6")):
        try:
            import cv2  # noqa: F401
            import numpy  # noqa: F401
            from PySide6 import QtWidgets  # noqa: F401
        except (ImportError, OSError):
            print("DLL 로드 오류입니다. Windows N 에디션이라면 미디어 기능 팩도 확인하세요.", flush=True)
            raise
        print("[MapHalo] 앱을 종료할 때까지 이 창을 열어 두세요.", flush=True)
        runpy.run_path(str(ROOT / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
