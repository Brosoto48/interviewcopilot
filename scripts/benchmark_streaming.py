"""
Measure the transcription pipeline against a real recording.

Run this on the machine that will run the interview. It reports the numbers
that matter:

    WER             word error rate against a reference transcript
    latency         seconds from the end of a window to its text
    speed           audio seconds processed per second of wall clock
    CPU / RAM       CPU time per audio second, peak memory
    missing audio   speech the segmenter skipped

Two modes:

    # 1. A WAV file plus its reference transcript
    py scripts/benchmark_streaming.py --wav interview.wav --reference interview.txt

    # 2. Record the PC output (e.g. a YouTube interview) for 5 minutes
    py scripts/benchmark_streaming.py --record 300 --reference interview.txt

A reference transcript is required to say anything honest about accuracy, so
the script refuses to print a WER without one.
"""

from __future__ import annotations

import argparse
import resource
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.streaming import (  # noqa: E402
    SpeechSegmenter,
    clean_transcript_text,
    merge_overlapping_text,
    word_error_rate,
)


def read_wav(path: Path):
    """Read a WAV file as 16 kHz mono float32 (no extra dependencies)."""
    import wave

    import numpy as np

    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
        width = handle.getsampwidth()

    if width != 2:
        raise SystemExit("Only 16-bit WAV files are supported; export as 16-bit PCM.")
    samples = np.frombuffer(frames, dtype="<i2").astype("float32") / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    if rate != 16000:
        duration = samples.shape[0] / float(rate)
        count = max(int(round(duration * 16000)), 1)
        source = np.linspace(0.0, duration, samples.shape[0], endpoint=False)
        target = np.linspace(0.0, duration, count, endpoint=False)
        samples = np.interp(target, source, samples).astype("float32")
    return samples


def record(seconds: float, device_index: int | None = None):
    """Record the PC output (the interviewer) through soundcard."""
    import numpy as np
    import soundcard

    microphones = list(soundcard.all_microphones(include_loopback=True))
    loopbacks = [m for m in microphones if getattr(m, "isloopback", False)]
    if not loopbacks:
        raise SystemExit("No loopback device found: play the interview while recording.")
    microphone = loopbacks[device_index or 0]
    print(f"Recording {seconds:.0f}s from {microphone.name} ... play the interview now.")
    chunks = []
    with microphone.recorder(samplerate=48000, channels=2) as recorder:
        block = 4800  # 0.1 s
        for _ in range(int(seconds * 10)):
            chunks.append(recorder.record(numframes=block))
    data = np.concatenate(chunks).mean(axis=1).astype("float32")
    duration = data.shape[0] / 48000.0
    count = int(duration * 16000)
    source = np.linspace(0.0, duration, data.shape[0], endpoint=False)
    target = np.linspace(0.0, duration, count, endpoint=False)
    return np.interp(target, source, data).astype("float32")


def run(samples, reference: str, model: str, device: str, beam_size: int):
    from modules.transcriber import Transcriber

    transcriber = Transcriber(
        model_size=model, device=device, compute_type="auto", beam_size=beam_size
    )
    print(f"Loading {model} ...")
    load_started = time.perf_counter()
    transcriber.load()
    transcriber.warmup()
    load_seconds = time.perf_counter() - load_started

    segmenter = SpeechSegmenter()
    block = 16000 // 10  # feed in 0.1 s blocks, like a real capture stream
    windows = []
    cpu_started = time.process_time()
    wall_started = time.perf_counter()
    for start in range(0, samples.shape[0], block):
        windows.extend(segmenter.feed(samples[start : start + block]))
    windows.extend(segmenter.flush())
    segmentation_seconds = time.perf_counter() - wall_started

    texts = []
    previous = ""
    latencies = []
    processed_audio = 0.0
    transcribe_started = time.perf_counter()
    for window in windows:
        began = time.perf_counter()
        text = transcriber.transcribe_array(
            window.samples, language=None, initial_prompt=previous[-220:] or None
        )
        latencies.append(time.perf_counter() - began)
        processed_audio += window.duration
        if text:
            previous = merge_overlapping_text(previous, text)
            texts.append(text)
    transcribe_wall = time.perf_counter() - transcribe_started
    cpu_seconds = time.process_time() - cpu_started

    hypothesis = clean_transcript_text(previous) or clean_transcript_text(" ".join(texts))
    audio_seconds = samples.shape[0] / 16000.0
    wer = word_error_rate(reference, hypothesis)
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    print()
    print("=" * 62)
    print(f"Audio                    : {audio_seconds:.1f} s")
    print(f"Windows                  : {len(windows)} (avg {processed_audio / max(len(windows), 1):.1f} s)")
    print(f"Model load + warmup      : {load_seconds:.1f} s")
    print(f"Segmentation (buffering) : {segmentation_seconds:.2f} s wall")
    print(f"Transcription            : {transcribe_wall:.1f} s wall")
    print(f"Speed vs playback        : {audio_seconds / max(transcribe_wall, 1e-6):.2f}x realtime")
    print(f"CPU time per audio second: {cpu_seconds / max(audio_seconds, 1e-6):.2f} s")
    print(f"Latency per window       : median {statistics.median(latencies):.2f} s, "
          f"max {max(latencies):.2f} s")
    print(f"Peak RAM (process)       : {peak_mb:.0f} MB")
    print(f"WER vs reference         : {wer * 100:.1f} %")
    print(f"Silence skipped          : {segmenter.stats.skipped_silence_seconds:.1f} s")
    print(f"Speech sent to model     : {segmenter.stats.emitted_seconds:.1f} s")
    print("=" * 62)
    print()
    print("Hypothesis:")
    print(hypothesis)
    print()
    print("Reference:")
    print(clean_transcript_text(reference))

    if audio_seconds / max(transcribe_wall, 1e-6) < 1.0:
        print()
        print(
            "This machine transcribes slower than real time. The app keeps the "
            "audio and reports FALLING BEHIND; try base.en, or stt.device=cuda."
        )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path, help="16-bit WAV recording of the interview")
    parser.add_argument("--record", type=float, help="record the PC output for N seconds")
    parser.add_argument("--reference", type=Path, required=True, help="reference transcript (.txt)")
    parser.add_argument("--model", default="small.en")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--save-wav", type=Path, help="where to store a --record capture")
    args = parser.parse_args(argv)

    if not args.reference.exists():
        print(f"Reference transcript not found: {args.reference}", file=sys.stderr)
        return 2
    reference = args.reference.read_text(encoding="utf-8", errors="replace")
    if not reference.strip():
        print("The reference transcript is empty - WER would be meaningless.", file=sys.stderr)
        return 2

    if args.wav:
        if not args.wav.exists():
            print(f"WAV not found: {args.wav}", file=sys.stderr)
            return 2
        samples = read_wav(args.wav)
    elif args.record:
        samples = record(args.record)
        if args.save_wav:
            import wave

            import numpy as np

            with wave.open(str(args.save_wav), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(16000)
                handle.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
            print(f"Saved capture to {args.save_wav}")
    else:
        parser.error("pass --wav FILE or --record SECONDS")

    return run(samples, reference, args.model, args.device, args.beam_size)


if __name__ == "__main__":
    raise SystemExit(main())
