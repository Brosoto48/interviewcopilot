# Building InterviewCopilot for Windows (GitHub only)

This project is built by **GitHub Actions on a real Windows machine in the cloud**.
You do not install Python, run CMD, or compile anything.

You get two files:

| File | What it is |
| --- | --- |
| `InterviewCopilot_Setup.exe` | A normal Windows installer: Start-menu and optional desktop shortcut, uninstaller, keeps your data on upgrade. |
| `InterviewCopilot_Portable.zip` | The same app as a folder you can unzip anywhere (USB stick included). Its data lives next to it. |

Both are produced by [`.github/workflows/build-windows.yml`](../.github/workflows/build-windows.yml).

---

## What the build machine does for you

On every build it:

1. installs the dependencies,
2. runs the whole test suite (`91 tests`),
3. packages the app with PyInstaller (`InterviewCopilot.spec`),
4. runs the packaged `.exe` with **Python removed from `PATH`** and checks a
   self-test report — this is the "works without Python installed" proof,
5. builds `InterviewCopilot_Setup.exe` with Inno Setup,
6. silently installs it, runs the installed `.exe` self-test, then uninstalls it,
7. builds the portable ZIP,
8. uploads both files as a downloadable artifact (and attaches them to a GitHub
   Release when you push a tag like `v1.0.0`).

If any step fails, nothing is published — you never get a half-built installer.

---

## One-time setup: put the project on GitHub

You need a free GitHub account: <https://github.com/signup>.

1. Create a new repository: **New repository** → name it `interviewcopilot` →
   choose **Private** (or Public) → **Create repository**.
2. On the empty repository page click **uploading an existing file**.
3. Drag in the **contents** of the project folder (not the folder itself).
   Include the `.github` folder — that is the build definition.
   Do **not** upload `.venv`, `dist`, `build`, `__pycache__` or `.pytest_cache`
   (they are development leftovers and are ignored by git anyway).
4. Click **Commit changes**.
5. Open the **Actions** tab. If GitHub asks, click
   **I understand my workflows, go ahead and enable them**.
6. Select **Build Windows app** on the left → **Run workflow** → branch `main` →
   **Run workflow**.

The first build takes roughly 15–30 minutes (PyInstaller + faster-whisper).

---

## Downloading the two files

**From the Actions run (recommended while testing):**

1. Open **Actions → Build Windows app → the newest green run**.
2. Scroll to **Artifacts** at the bottom.
3. Download **`InterviewCopilot-Windows`** (a ZIP containing both files).
4. Unzip it. GitHub keeps artifacts for 90 days and artifacts require you to be
   signed in.

**As a public release (easy to re-download later):**

1. **Releases → Draft a new release** → tag `v1.0.0` → **Publish release**.
2. The workflow runs for the tag and attaches
   `InterviewCopilot_Setup.exe` and `InterviewCopilot_Portable.zip` to it.
3. Anyone can download them from the Releases page without signing in.

Every later code change you upload to `main` builds again automatically.

---

## Installing and running

### Installer

1. Run `InterviewCopilot_Setup.exe`.
2. If Windows shows **"Windows protected your PC"**: click **More info → Run
   anyway**. The app is not code-signed (a certificate costs money), so this
   warning is expected for a self-built app.
3. Finish the wizard. Launch **InterviewCopilot** from the Start menu.
4. To remove it later: **Settings → Apps → InterviewCopilot → Uninstall**
   (your data is kept; delete `%APPDATA%\InterviewCopilot` to remove it too).

### Portable

1. Unzip `InterviewCopilot_Portable.zip` anywhere (USB stick works).
2. Run `InterviewCopilot.exe` inside the `InterviewCopilot` folder.
3. Because `portable.txt` sits next to the exe, the database and documents are
   created in a `data` folder right there. Delete the folder and nothing is left
   behind.

---

## First run (5 minutes, needed for AI answers)

The app works before this step — resume/job parsing, preparation and history —
but answers need the local model.

1. Install Ollama (free, offline after the model download):
   <https://ollama.com/download/windows>.
2. Open InterviewCopilot → **Settings** → **Test connection**.
   You should see "Ollama is running".
3. Click **Download model**. The default `qwen2.5:3b` is about 2 GB and suits
   low-VRAM machines. Wait for the "ready" message.
4. Open **Live interview** → **Check AI** → it should read `AI: qwen2.5:3b ready`.
5. Audio: the first time you click **Start listening**, Windows asks for
   microphone permission (Settings → Privacy → Microphone). Speech recognition
   downloads its model (a few hundred MB) on first use.

No microphone? Type the question in the box on the Live interview page and click
**Analyze** — everything else behaves the same.

---

## Where your data lives

```
%APPDATA%\InterviewCopilot\
├── interviewcopilot.db        # SQLite: resumes, jobs, plans, interviews, settings
├── documents\resumes\         # copies of your uploaded resumes
├── documents\job_descriptions\
└── logs\interviewcopilot.log  # rotating log (1 MB × 3)
```

Updates and reinstalls never touch this folder.

---

## If the build fails

1. Open the red run → click the failed step → copy the last ~30 lines.
2. Send them to me; I will fix the workflow or the packaging.
3. Common causes:
   * a dependency released a new version with different bundling (pin the
     version in `requirements.txt`),
   * a PyInstaller hidden import is missing (add it to
     `InterviewCopilot.spec`),
   * Inno Setup changed its install path (the workflow already searches for
     `ISCC.exe`).

**Honest status:** the workflow, spec and installer script were written and
syntax-checked in a Linux environment, but GitHub Actions cannot be run from
there (no GitHub login). The **first** run may need a fix; the workflow fails
loudly instead of publishing a broken installer.
