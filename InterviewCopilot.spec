# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller build definition for InterviewCopilot (Windows, one-folder mode).

Run from the project root:

    pyinstaller --noconfirm InterviewCopilot.spec

Result: ``dist/InterviewCopilot/InterviewCopilot.exe`` plus its support files.
One-folder mode (instead of one-file) starts faster and lets the portable ZIP
simply be that folder.

The collect_all() calls pull in the data files and native DLLs of the optional
packages (speech recognition, audio, numpy). They are wrapped in try/except so a
missing optional package never breaks the build.
"""

from PyInstaller.utils.hooks import collect_all

datas = []
binaries = []
hiddenimports = []

for package in (
    "faster_whisper",
    "ctranslate2",
    "tokenizers",
    "av",
    "onnxruntime",
    "huggingface_hub",
    "sounddevice",
    "soundcard",
    "numpy",
):
    try:
        package_datas, package_binaries, package_hidden = collect_all(package)
    except Exception:
        continue
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hidden

hiddenimports += [
    "pypdf",
    "docx",
    "sqlite3",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "modules.audio_capture",
    "modules.transcriber",
    "modules.ollama_client",
    "modules.answer_engine",
    "modules.retrieval",
    "modules.question_detector",
    "modules.live_session",
]

a = Analysis(
    ["app.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "pytest", "matplotlib", "scipy", "pandas"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="InterviewCopilot",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="InterviewCopilot",
)
