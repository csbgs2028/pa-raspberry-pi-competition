#!/usr/bin/env python3
"""Live speech-to-text on a Raspberry Pi 5 with faster-whisper (tiny model).

Whisper is not a streaming model, so this works in chunks:
  * a simple energy gate detects when someone starts/stops speaking
  * while speech is ongoing, the audio so far is re-transcribed about once a
    second and shown as a "partial" line (it may change as more audio arrives)
  * after a short pause, the phrase is transcribed once more and printed as final

Setup:
    sudo apt install libportaudio2
    pip install faster-whisper sounddevice numpy
    (the model downloads automatically on first run, so the Pi needs internet once)

Run:
    python live_stt_whisper.py --list-devices
    python live_stt_whisper.py --device 2 --channels 4
"""

import argparse
import collections
import queue
import sys

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
BLOCK_SECONDS = 0.125
BLOCK_FRAMES = int(SAMPLE_RATE * BLOCK_SECONDS)

audio_q: "queue.Queue[np.ndarray]" = queue.Queue()


def make_callback(channels: int, use_channel):
    """Audio callback: reduce multichannel input to mono int16 blocks."""

    def callback(indata, frames, time_info, status):
        if status:
            print(status, file=sys.stderr)
        if channels == 1:
            mono = indata[:, 0]
        elif use_channel is not None:
            mono = indata[:, use_channel]  # one specific mic
        else:
            mono = indata.mean(axis=1)  # average all mics
        audio_q.put(mono.astype(np.int16))

    return callback


def on_partial(text: str) -> None:
    """Called while someone is still speaking (text may change)."""
    sys.stdout.write("\r\033[K" + text)
    sys.stdout.flush()


def on_final(text: str) -> None:
    """Called when a phrase is finished. Hook for sending to a phone/screen."""
    sys.stdout.write("\r\033[K" + text + "\n")
    sys.stdout.flush()


def transcribe(model: WhisperModel, blocks, language) -> str:
    audio = np.concatenate(blocks).astype(np.float32) / 32768.0
    if len(audio) < SAMPLE_RATE * 0.4:  # too short, whisper tends to hallucinate
        return ""
    segments, _ = model.transcribe(
        audio,
        language=language,
        beam_size=1,
        without_timestamps=True,
        condition_on_previous_text=False,
        vad_filter=False,
    )
    return " ".join(s.text.strip() for s in segments).strip()


def rms(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))


def calibrate(seconds: float = 1.0) -> float:
    """Measure background noise so the speech threshold adapts to the room."""
    print("Calibrating background noise, stay quiet...")
    levels = []
    for _ in range(int(seconds / BLOCK_SECONDS)):
        levels.append(rms(audio_q.get()))
    floor = float(np.mean(levels))
    return max(floor * 3.0, 150.0)


def main() -> None:
    p = argparse.ArgumentParser(description="Live STT with faster-whisper")
    p.add_argument("--model", default="tiny.en", help="tiny.en (English) or tiny (multilingual)")
    p.add_argument("--language", default="en", help="language code, or 'auto'")
    p.add_argument("--device", type=int, default=None, help="audio input device index")
    p.add_argument("--channels", type=int, default=1, help="channels the device provides")
    p.add_argument("--use-channel", type=int, default=None, help="use only this channel (0-based)")
    p.add_argument("--threshold", type=float, default=None, help="speech RMS threshold (auto if unset)")
    p.add_argument("--end-silence", type=float, default=0.7, help="seconds of silence that end a phrase")
    p.add_argument("--max-phrase", type=float, default=15.0, help="force a final after this many seconds")
    p.add_argument("--interim-every", type=float, default=1.0, help="seconds between partial updates")
    p.add_argument("--threads", type=int, default=4, help="CPU threads for the model")
    p.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    args = p.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    language = None if args.language == "auto" else args.language
    model = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=args.threads)

    end_blocks = max(1, int(args.end_silence / BLOCK_SECONDS))
    max_blocks = int(args.max_phrase / BLOCK_SECONDS)
    interim_blocks = max(1, int(args.interim_every / BLOCK_SECONDS))

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=args.channels,
            dtype="int16",
            blocksize=BLOCK_FRAMES,
            device=args.device,
            callback=make_callback(args.channels, args.use_channel),
        ):
            threshold = args.threshold if args.threshold else calibrate()
            print(f"Listening... (threshold {threshold:.0f}, Ctrl+C to stop)")

            preroll = collections.deque(maxlen=2)  # keep a bit of audio before speech starts
            phrase: list = []
            speaking = False
            silence = 0
            since_interim = 0

            while True:
                block = audio_q.get()
                voiced = rms(block) > threshold

                if not speaking:
                    if voiced:
                        speaking = True
                        phrase = list(preroll) + [block]
                        silence = 0
                        since_interim = 0
                    else:
                        preroll.append(block)
                    continue

                phrase.append(block)
                silence = 0 if voiced else silence + 1
                since_interim += 1

                finished = silence >= end_blocks or len(phrase) >= max_blocks
                if finished:
                    text = transcribe(model, phrase, language)
                    if text:
                        on_final(text)
                    else:
                        sys.stdout.write("\r\033[K")
                    speaking = False
                    phrase = []
                    preroll.clear()
                elif since_interim >= interim_blocks and audio_q.qsize() < 8:
                    # skip partials if we're falling behind real time
                    text = transcribe(model, phrase, language)
                    if text:
                        on_partial(text)
                    since_interim = 0
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

