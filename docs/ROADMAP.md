# InterviewCopilot roadmap

Status legend: `[x]` implemented and tested · `[~]` implemented, needs hardware
verification · `[ ]` pending

Version: 1.0.0 · Test suite: 91 passing

## Phase 1 — Foundation, Resume Manager, Job Description Manager  ✅

- [x] Project structure, `config.py`, single data folder, portable mode
- [x] SQLite schema + connection/settings helpers (`database/db.py`)
- [x] `document_extractor.py` — PDF (pypdf), DOCX (python-docx), TXT extraction
- [x] Text normalization, scanned-PDF and legacy `.doc` error handling
- [x] Resume parsing: summary, employment history, skills, education, projects
- [x] Resume Manager: multiple profiles, local copies, active profile, replace, delete
- [x] Job Description Manager: file/pasted text, analysis, question bank
- [x] CLI (`app.py`) for testing without a GUI

## Phase 2 — Desktop shell (PySide6)  ✅

- [x] Dark theme, sidebar navigation, status bar
- [x] Dashboard with live counts and roadmap hints
- [x] Resume page and Job Description page wired to the managers
- [x] Settings page writing to the `settings` table
- [x] Background worker pattern for imports/parsing

## Phase 3 — Interview Preparation & History  ✅

- [x] `preparations` table + `prep_manager.py` (pairing, question bank, STAR notes, progress)
- [x] Preparation page: plan list, pairing dialog, tick marks, STAR editor
- [x] `interviews` table + `history_manager.py` (date/stage/outcome validation)
- [x] Interview History page with editable detail form and delete confirmation
- [x] Upgrade path: Phase 2 databases gain the new tables without data loss

## Phase 4 — Ollama integration  ✅

- [x] `ollama_client.py` (stdlib `urllib`): `/api/tags`, `/api/pull`, streaming `/api/chat`
- [x] Friendly errors: not running, model missing, HTTP failures, timeouts
- [x] Cancellation (partial answer kept), temperature and `num_ctx` options
- [x] Settings: Test connection, Download model, CPU-friendly `qwen2.5:3b` default
- [x] Tested against a fake local Ollama server, including streaming and pull progress

## Phase 5 — Retrieval & grounded answers  ✅

- [x] `retrieval.py`: chunking + TF-IDF search over resume and job text
- [x] `answer_engine.py`: strict grounding prompt, excerpt injection, short spoken answers
- [x] Conversation history (capped) for follow-up questions
- [x] Question classification (intro, behavioural, SQL, Excel, MDM, data quality, salary...)
- [x] Answer screen shows the excerpts used

## Phase 6 — Live audio  ✅ code / [~] hardware

- [x] Microphone capture (`sounddevice`) with 1-second blocks
- [x] Windows system audio via WASAPI loopback (`soundcard`), graceful fallback
- [x] `transcriber.py`: faster-whisper wrapper, CPU int8, lazy model load
- [x] `audio_worker.py`: capture + transcription on a Qt thread, never blocks the UI
- [x] Question detection: interrogatives, request phrases, fragment growth, de-duplication
- [~] Real microphone/loopback capture and Whisper speed on the target PC

## Phase 7 — Live Interview page  ✅ code / [~] hardware

- [x] Transcript, detected question, streaming answer, sources, copy button
- [x] Start/Stop listening, AI status chip, stop-answer button
- [x] Type-a-question fallback when no audio is available
- [x] Errors surfaced as dialogs with actionable text
- [~] End-to-end run with microphone + Zoom/Teams/Meet audio

## Phase 8 — Quality pass

- [x] Rotating log file + unhandled-exception logging
- [x] Friendly degradation when optional packages or devices are missing
- [x] CPU-only defaults, low-VRAM model, context limit
- [x] README, download guide, troubleshooting table
- [~] Manual Windows session: install, first run, 30-minute interview, memory use

## Phase 9 — Packaging  ✅ configured / [ ] first run

- [x] `InterviewCopilot.spec` (PyInstaller, one-folder, optional-package collection)
- [x] `installer/installer.iss` (Inno Setup: shortcuts, uninstaller, data preserved)
- [x] `.github/workflows/build-windows.yml`: tests → PyInstaller → exe self-test
      with Python removed from PATH → installer → silent install/run/uninstall
      verification → portable ZIP → artifacts + release
- [x] `--self-test` mode inside the app for CI verification
- [ ] First GitHub Actions run on Windows (requires the project to be pushed)
- [ ] Downloaded installer and portable ZIP verified on your PC
