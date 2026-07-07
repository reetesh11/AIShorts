"""
Procedural ambient music bed — zero-cost, zero-API background music.

Synthesises a soft pad from layered sine harmonics over a slow chord
progression, cross-faded chord to chord, with gentle tremolo. Designed to sit
far under a voiceover (mixed at music.bg_volume), not to be listened to alone.
"""

import wave
from pathlib import Path

import numpy as np

_SAMPLE_RATE = 44100
_CHORD_SECONDS = 5.0

# Chord progressions as semitone offsets from the root (triads + colour tone)
_MOODS = {
    # I – vi – IV – V, major: neutral/warm
    "calm":       {"root_hz": 196.0, "chords": [(0, 4, 7, 14), (9, 12, 16, 21), (5, 9, 12, 19), (7, 11, 14, 19)]},
    # i – VI – III – VII, natural minor: tension/wonder
    "mysterious": {"root_hz": 174.6, "chords": [(0, 3, 7, 12), (8, 12, 15, 20), (3, 7, 10, 15), (10, 14, 17, 22)]},
    # I – V – vi – IV, major pop: bright/forward motion
    "uplifting":  {"root_hz": 220.0, "chords": [(0, 4, 7, 12), (7, 11, 14, 19), (9, 12, 16, 21), (5, 9, 12, 17)]},
}

_TONE_TO_MOOD = {
    "excited": "uplifting", "energetic": "uplifting", "inspiring": "uplifting",
    "mysterious": "mysterious", "dramatic": "mysterious",
    "calm": "calm", "warm": "calm", "neutral": "calm",
}


def mood_from_scene_plans(scene_plans: list[dict]) -> str:
    """Majority vote over the screenplay's voiceover tones."""
    votes: dict[str, int] = {}
    for scene in scene_plans:
        for line in scene.get("voiceover_lines", []):
            mood = _TONE_TO_MOOD.get(line.get("tone", "neutral"), "calm")
            votes[mood] = votes.get(mood, 0) + 1
    return max(votes, key=votes.get) if votes else "calm"


def _chord_wave(root_hz: float, semitones: tuple[int, ...], n_samples: int) -> np.ndarray:
    t = np.arange(n_samples) / _SAMPLE_RATE
    out = np.zeros(n_samples)
    for i, st in enumerate(semitones):
        freq = root_hz * (2 ** (st / 12))
        # Fundamental plus a quiet octave for warmth; higher chord tones quieter
        amp = 1.0 / (i + 1.5)
        out += amp * np.sin(2 * np.pi * freq * t)
        out += 0.25 * amp * np.sin(2 * np.pi * freq * 2 * t)
    return out


def generate_music_bed(mood: str, duration_sec: float, out_path: str | Path) -> str:
    """Render a `duration_sec` ambient pad to a 16-bit WAV; returns the path."""
    spec = _MOODS.get(mood, _MOODS["calm"])
    total = int(duration_sec * _SAMPLE_RATE)
    chord_len = int(_CHORD_SECONDS * _SAMPLE_RATE)
    fade_len = chord_len // 3

    audio = np.zeros(total + chord_len)
    chords = spec["chords"]
    pos, i = 0, 0
    while pos < total:
        wave_chunk = _chord_wave(spec["root_hz"], chords[i % len(chords)], chord_len)
        env = np.ones(chord_len)
        env[:fade_len] = np.linspace(0, 1, fade_len)
        env[-fade_len:] = np.linspace(1, 0, fade_len)
        audio[pos: pos + chord_len] += wave_chunk * env
        pos += chord_len - fade_len          # overlap the cross-fades
        i += 1

    audio = audio[:total]
    # Slow tremolo so the pad breathes instead of droning
    t = np.arange(total) / _SAMPLE_RATE
    audio *= 0.85 + 0.15 * np.sin(2 * np.pi * 0.15 * t)
    # Overall fade in/out
    edge = min(int(1.5 * _SAMPLE_RATE), total // 4)
    audio[:edge] *= np.linspace(0, 1, edge)
    audio[-edge:] *= np.linspace(1, 0, edge)
    # Normalise softly — this is a bed, not a lead
    audio = audio / (np.max(np.abs(audio)) + 1e-9) * 0.5

    pcm = (audio * 32767).astype(np.int16)
    out_path = Path(out_path)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(_SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return str(out_path)
