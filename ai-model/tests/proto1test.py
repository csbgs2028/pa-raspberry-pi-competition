from pathlib import Path
from faster_whisper import WhisperModel

# Find the parent directory of the script (ai-model/)
base_dir = Path(__file__).resolve().parent.parent
audio_path = base_dir / "arth_rp.wav"

model = WhisperModel("tiny", compute_type="int8")

# Use the absolute path we just built
segments, info = model.transcribe(str(audio_path))

for segment in segments:
    print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))
