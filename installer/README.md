# Installer and packaging

Everything here is used by the Windows CI workflow; you do not run it by hand
unless you want to.

| File | Purpose |
| --- | --- |
| `../InterviewCopilot.spec` | PyInstaller definition (one-folder build with PySide6, speech and audio packages). |
| `installer.iss` | Inno Setup 6 script producing `InterviewCopilot_Setup.exe`. |
| `../.github/workflows/build-windows.yml` | Runs tests, packages, verifies the exe without Python, builds installer + portable ZIP, uploads artifacts. |

## What the two deliverables are

* **`InterviewCopilot_Setup.exe`** — per-user install (no admin needed) in
  `%LOCALAPPDATA%\Programs\InterviewCopilot` by default, Start-menu entry,
  optional desktop icon, uninstaller. User data stays in
  `%APPDATA%\InterviewCopilot` and is never deleted by install, upgrade or
  uninstall.
* **`InterviewCopilot_Portable.zip`** — the same one-folder build plus
  `portable.txt`; the app then stores its database and documents in `data\`
  beside the exe, so the folder can live on a USB stick.

## Manual build (optional, for developers)

Requires Python 3.12, Inno Setup 6 and a Windows machine:

```bat
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
py -m pytest -q
pyinstaller --noconfirm InterviewCopilot.spec
"C:\Program Files (x86)\Inno Setup 6\ISCC.exe" installer\installer.iss
```

Outputs: `dist\InterviewCopilot\`, `dist\InterviewCopilot_Setup.exe`.

## Notes

* The build is **unsigned**. Windows SmartScreen will warn on first launch;
  code-signing certificates cost money and this project is zero-budget.
* Models are not bundled: Ollama pulls the AI model, faster-whisper downloads
  the speech model on first use.
* `InterviewCopilot.exe --self-test --self-test-output report.json` verifies a
  build headlessly (database, modules, retrieval, prompt, detector, all pages)
  and returns exit code 0 only if everything works.
