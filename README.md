# InterviewCopilot

A personal, **100% local, zero-cost** AI interview copilot for Windows. It reads
your resume and the job description, listens to the interview, spots the
interviewer's questions, and suggests short spoken answers built from your real
experience. No accounts, no cloud AI, no telemetry, no subscription.

> **Status:** version 1.0.0 — all application features are implemented and
> covered by tests (91 passing). The Windows installer and portable ZIP are built
> by GitHub Actions; see **[docs/BUILD_WINDOWS.md](docs/BUILD_WINDOWS.md)** for
> the exact download steps. The audio pipeline still needs a first run on real
> Windows hardware (microphone + call audio), which cannot be tested on the Linux
> build machine.

---

## Get the Windows app (no Python needed)

1. Put this project on GitHub (once) — see
   [docs/BUILD_WINDOWS.md](docs/BUILD_WINDOWS.md).
2. GitHub's Windows machine runs the tests, packages the app, verifies the
   `.exe` **without Python on `PATH`**, builds the installer, installs and
   uninstalls it silently, and uploads:
   * `InterviewCopilot_Setup.exe`
   * `InterviewCopilot_Portable.zip`
3. Download them from the **Actions → Artifacts** section of the run, or from
   **Releases** if you publish a tag.

Unsigned apps show "Windows protected your PC" once; click *More info → Run
anyway*. Data lives in `%APPDATA%\InterviewCopilot` (or next to the exe in
portable mode) and survives upgrades.

---

## What it does

| Area | Features |
| --- | --- |
| **Resume profiles** | Import PDF/DOCX, multiple named profiles, one active, parsed titles/skills/experience, preview, rename, replace, delete. Files are copied into the app folder. |
| **Job descriptions** | PDF/DOCX/TXT or pasted text; company, resume link; offline analysis of technical/soft skills, responsibilities, qualifications, keywords; 30+ question bank; re-analyze. |
| **Interview preparation** | Plans that pair a resume with a job; STAR notes per question; "answered" progress per plan. |
| **Interview history** | Log date, company, stage, outcome, notes, linked resume/job; edit, sort, delete. |
| **Live interview** | Microphone + system-audio capture, local speech recognition, question detection, streaming grounded answer, source excerpts, copy button, and a type-a-question fallback. |
| **Settings** | Ollama address/model/temperature/context, speech model/device, system-audio toggle, connection test, model download, data folder. |
| **All local** | SQLite database, local Ollama model, local Whisper model, rotating log file. No network use except downloading models you ask for. |

### Accuracy rules (built into the prompt and the UI)

* The answer engine may only use **excerpts from your resume and the job
  description**. The prompt forbids inventing employers, dates, tools, metrics
  or achievements.
* When the resume has no evidence, the model is told to say so and offer a
  structure for *your* answer instead.
* The Live page shows the exact excerpts used, so you can see what an answer was
  based on.
* The app never writes STAR notes or work history for you.
* This tool helps you prepare and speak; it does not hide anything from an
  interviewer or monitor an employer.

---

## Architecture

```
InterviewCopilot/
├── app.py                     # entry point: GUI by default, CLI commands, --self-test
├── config.py                  # paths, portable mode, limits, default settings
├── requirements.txt
├── InterviewCopilot.spec      # PyInstaller build definition
│
├── database/db.py             # SQLite schema (resumes, jobs, preparations, interviews, settings)
│
├── modules/
│   ├── document_extractor.py  # PDF/DOCX/TXT -> text, text -> structured resume
│   ├── resume_manager.py      # resume profiles
│   ├── job_manager.py         # job analysis + question bank
│   ├── prep_manager.py        # preparation plans + STAR notes
│   ├── history_manager.py     # interview history
│   ├── retrieval.py           # local TF-IDF retrieval over resume/JD chunks
│   ├── ollama_client.py       # Ollama HTTP client (streaming, pull, tags)
│   ├── answer_engine.py       # grounded prompt + short spoken answers
│   ├── question_detector.py   # question detection, de-duplication, classification
│   ├── audio_capture.py       # microphone (sounddevice) + system audio (soundcard)
│   ├── transcriber.py         # faster-whisper wrapper (lazy)
│   ├── live_session.py        # transcript + detection + answer pipeline
│   └── logging_setup.py       # rotating log + crash logging
│
├── gui/
│   ├── main_window.py         # sidebar + 7 pages, run_app()
│   ├── theme.py               # dark theme
│   ├── workers.py             # background thread helper
│   ├── audio_worker.py        # audio + transcription thread
│   ├── widgets.py             # cards, chips, dialogs, formatting
│   └── pages/                 # dashboard, resumes, jobs, live, preparation, history, settings
│
├── tests/                     # 91 tests (logic + headless GUI + self-test)
├── installer/installer.iss    # Inno Setup script
├── .github/workflows/build-windows.yml
├── docs/ROADMAP.md
├── docs/BUILD_WINDOWS.md
└── README.md
```

**Design rules**

| Rule | Why |
| --- | --- |
| UI-free business logic | Every manager, detector and client is testable from the terminal without a window. |
| One writable data folder | `%APPDATA%\InterviewCopilot`, overridable with `INTERVIEWCOPILOT_DATA_DIR`, or beside the exe when `portable.txt` exists. |
| No absolute paths in the database | Uploaded files are stored under UUID names inside the data folder. |
| Deterministic offline analysis | Job skills/questions use rules, so they work without the AI model. |
| Optional heavy dependencies | Audio, speech and the model are imported lazily; missing pieces show a clear message instead of crashing the app. |
| Slow work off the UI thread | Document parsing, audio, transcription and generation all run on worker threads. |

---

## Run from source (development)

```bat
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
py app.py
```

Linux/macOS works for everything except system-audio loopback; Qt needs its
usual X/GL libraries on Linux.

CLI commands (useful when something looks wrong):

```bat
py app.py doctor                          REM environment + data folder check
py app.py list-resumes
py app.py add-resume "Data Analyst" "C:\path\resume.pdf"
py app.py add-job "Data Analyst" "C:\path\jd.pdf" --company "Northwind"
py app.py --self-test --self-test-output report.json
```

---

## Tests

```bat
py -m pytest -q
```

`91 passed` — document extraction, resume/job/preparation/history managers,
retrieval ranking, the Ollama client (against a fake local server), grounded
prompt construction, question detection and de-duplication, audio/transcriber
plumbing (with fake devices/models), the live session, seven GUI pages headless,
and the packaged-build self-test.

Not covered by tests (needs your hardware): real microphone input, Windows
loopback capture, real Whisper transcription speed, and a real Ollama model's
answer quality.

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `No module named 'docx'` / `'pypdf'` / `'PySide6'` | Activate the venv, then `py -m pip install -r requirements.txt`. |
| `No readable text was found` | The PDF is a scan. Upload the DOCX or a text-based PDF. |
| "Cannot reach Ollama" | Start Ollama (Start menu) and check the address in Settings. |
| "The model ... is not installed" | Settings → **Download model**. |
| "Speech recognition needs the 'faster-whisper' package" | Reinstall from `requirements.txt`. |
| No audio / mic not found | Windows Settings → Privacy → Microphone; check the device in Settings. |
| No system audio (interviewer not transcribed) | Enable `Capture system audio` in Settings; some setups need a headset/loopback device. |
| Answers are slow | Normal for CPU inference. `qwen2.5:3b` is the low-RAM default; close other apps. |
| `Windows protected your PC` | Expected for unsigned builds: *More info → Run anyway*. |

Log file: `%APPDATA%\InterviewCopilot\logs\interviewcopilot.log`.

---

## Roadmap and honest status

| Phase | Status |
| --- | --- |
| 1. Foundation, resume + job managers | ✅ tested |
| 2. Desktop shell | ✅ tested headless |
| 3. Preparation plans + interview history | ✅ tested |
| 4. Ollama integration (detect, pull, stream) | ✅ tested against a fake server; needs a real model check on your PC |
| 5. Retrieval + grounded answers | ✅ tested |
| 6. Audio capture + speech recognition | ✅ code + tests; **hardware check pending** |
| 7. Live interview screen | ✅ tested with a stub engine; **hardware check pending** |
| 8. Quality pass | error surfaces, logging and CPU defaults done; manual Windows run pending |
| 9. Installer + portable build | ✅ workflow, spec and Inno Setup script written and syntax-checked; **first GitHub Actions run pending** |

Nothing is claimed twice: a ✅ means code plus automated tests, not a manual
Windows session. Details in [docs/ROADMAP.md](docs/ROADMAP.md).
