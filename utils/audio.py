"""Audio I/O: microphone recording, faster-whisper transcription, TTS playback."""

import os
import sys
import time
import subprocess
import threading
import numpy as np


def load_whisper(size: str = "small"):
    """Load and return a faster-whisper model. Call once before the Q&A loop."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise ImportError("faster-whisper required: pip install faster-whisper")
    return WhisperModel(size, device="cpu", compute_type="int8")


def record_until_enter(sample_rate: int = 16000) -> np.ndarray:
    """Record from the microphone until the user presses Enter.

    Returns a float32 mono numpy array at *sample_rate* Hz.
    """
    try:
        import sounddevice as sd
    except ImportError:
        raise ImportError("sounddevice required: pip install sounddevice")

    chunks = []
    stop_event = threading.Event()

    def _cb(indata, frames, time_info, status):
        if not stop_event.is_set():
            chunks.append(indata.copy())

    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", callback=_cb):
        sys.stdin.readline()
        stop_event.set()

    if not chunks:
        return np.zeros(1, dtype="float32")
    return np.concatenate(chunks, axis=0).flatten()


def record_until_event(stop_event: threading.Event, sample_rate: int = 16000) -> np.ndarray:
    """Record from microphone until stop_event is set. Used by the GUI."""
    try:
        import sounddevice as sd
    except ImportError:
        raise ImportError("sounddevice required: pip install sounddevice")

    chunks = []

    def _cb(indata, frames, time_info, status):
        if not stop_event.is_set():
            chunks.append(indata.copy())

    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", callback=_cb):
        stop_event.wait()

    if not chunks:
        return np.zeros(1, dtype="float32")
    return np.concatenate(chunks, axis=0).flatten()


def transcribe(audio: np.ndarray, model) -> str:
    """Transcribe a float32 audio array using a loaded faster-whisper model."""
    import tempfile
    import wave
    from pathlib import Path

    audio_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    with wave.open(str(tmp_path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(audio_int16.tobytes())
    segments, _ = model.transcribe(str(tmp_path), language="en", beam_size=5)
    text = " ".join(seg.text.strip() for seg in segments)
    tmp_path.unlink(missing_ok=True)
    return text.strip()


def speak_subprocess(text: str) -> None:
    """Speak *text* via gTTS + mpg123 subprocess — safe to call from any thread."""
    if not text.strip():
        return
    import hashlib, tempfile
    from pathlib import Path
    cache_dir = Path.home() / '.cache' / 'explain_robot_tts'
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(text[:500].encode()).hexdigest()
    mp3 = cache_dir / f"{key}.mp3"
    try:
        if not mp3.exists():
            from gtts import gTTS
            gTTS(text=text[:500], lang='en', slow=False).save(str(mp3))
        subprocess.run(["mpg123", "-q", str(mp3)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        # fallback to espeak-ng if gTTS or mpg123 fails
        try:
            subprocess.run(["espeak-ng", text[:500]], capture_output=True)
        except Exception as exc:
            print(f"[TTS unavailable: {exc}]")


def speak(text: str) -> None:
    """Speak *text* using gTTS + pygame. Falls back to espeak-ng if unavailable."""
    if not text.strip():
        return
    try:
        import tempfile
        import pygame
        from gtts import gTTS

        tts = gTTS(text=text, lang='en', slow=False)
        with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as tmp:
            tmp_path = tmp.name
        tts.save(tmp_path)

        if not pygame.mixer.get_init():
            pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
        pygame.mixer.music.load(tmp_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.05)
        os.unlink(tmp_path)
        return
    except Exception:
        pass
    try:
        subprocess.run(["espeak-ng", text], check=True, capture_output=True)
    except Exception as e:
        print(f"[TTS unavailable: {e}]")
