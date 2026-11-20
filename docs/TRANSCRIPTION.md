# Transcription pipeline

What was wrong, what changed, and how to check it on your own machine.

## Root causes found in the old code

1. **One second per Whisper call.** Audio was captured in 1 s blocks and each
   block was sent to `model.transcribe()` on its own. Whisper re-runs its whole
   encoder for every call, so 1 s of audio cost almost as much as 30 s. Text
   could never keep up with playback.
2. **Audio was silently dropped.** `AudioWorker._push` discarded the *oldest*
   block whenever the 64-block queue was full. That is exactly the "words are
   missing" symptom: the slower the CPU, the more speech disappeared.
3. **Capture and recognition in one loop.** While `transcribe()` ran, nothing
   drained the queue, so it filled and started dropping.
4. **No overlap between chunks**, so a word spoken across a cut was truncated
   at both ends.
5. **No sentence boundaries.** Question detection ran on whatever fragment
   happened to end; "how do you" was discarded and never joined with the rest of
   the question.
6. **`base.en`, beam 1, second VAD pass.** Small model, greedy decoding, and a
   VAD that deleted the quiet start of a question.

## What the pipeline does now

```
microphone thread -> SpeechSegmenter(candidate)  -> queue (never drops)
loopback thread   -> SpeechSegmenter(interviewer) -> queue (never drops)
worker thread     -> Transcriber -> text -> Qt signals -> Live page
```

* `modules/streaming.py` buffers blocks, finds real pauses with a 20 ms energy
  check, and emits windows of 1-14 s. The hard cap is placed on the quietest
  frame so a word is not split. Consecutive windows overlap by 0.6 s.
* `merge_overlapping_text` removes the duplicated words, so nothing is said
  twice and nothing is lost at a boundary.
* `gui/audio_worker.py` keeps every window in a queue. If the machine cannot
  keep up the backlog grows and the chip says `FALLING BEHIND`; audio is
  preserved, and seconds that had to be dropped (only after an hour of backlog)
  are shown.
* `Transcriber` uses `small.en`, beam 5, `condition_on_previous_text=False`,
  `vad_filter=False` (the segmenter already did it), temperature fallback, a
  warm-up pass, and `initial_prompt` with the previous sentence so names and
  acronyms stay consistent. CUDA is used only when it genuinely works; CPU int8
  otherwise.
* The Live page shows finalised lines with timestamps, the text currently being
  decoded separately, LIVE/PROCESSING/FALLING BEHIND, backlog, speed, and
  Copy / Export TXT / Export DOCX.
* A question cut in half by a window boundary is held and joined with the next
  window before the AI is asked (`LiveSession.pending_question`).
* The answer format selector (paragraph, bullets, concise, detailed, STAR) is
  sent to the model as a system instruction.

## Measuring it properly

Accuracy claims need a reference transcript:

```bat
py scripts/benchmark_streaming.py --record 300 --reference interview.txt
py scripts/benchmark_streaming.py --wav interview.wav --reference interview.txt --model large-v3 --device cuda
```

It prints WER, latency per window, audio seconds per wall second, CPU time per
audio second, peak RAM, and how much silence the segmenter skipped. Run it on
the machine that will run the interview: this repository's CI has no sound card
and no downloaded model, so only the logic is tested there.

## Known limitations

* One recogniser instance means windows are transcribed one at a time. On a
  slow CPU with `medium.en` the backlog will grow; the app says so instead of
  dropping audio. `base.en` or `stt.device=cuda` is the remedy.
* Speaker separation is by source (your microphone vs the PC output), not by
  voice. Two interviewers on the same call are both "Interviewer".
* English is the configured language; the model itself is multilingual but the
  command phrases are English.
