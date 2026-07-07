"""
Derives length/orientation targets from the user's format choice so every
agent speaks the same numbers. Defaults preserve the original short-form
behaviour when the state carries no format (e.g. main.py CLI).
"""

_WORDS_PER_MINUTE = 175          # calibrated: edge-tts speaks ~160 wpm effective, and the
                                 # screenplay agent compresses the script into shorter lines
_SECONDS_PER_SCENE = 12          # one visual beat every ~12s


def format_spec(state: dict) -> dict:
    fmt = state.get("video_format") or "short"
    duration = int(state.get("target_duration_sec") or 60)

    word_target = int(duration / 60 * _WORDS_PER_MINUTE)
    scene_target = max(round(duration / _SECONDS_PER_SCENE), 5)

    if fmt == "long":
        format_label = "long-form YouTube video"
        orientation_rule = ("Landscape/widescreen composition only (16:9 frame) — "
                            "cinematic horizontal framing")
    else:
        format_label = "YouTube Short"
        orientation_rule = "Portrait/vertical composition only (9:16 frame)"

    return {
        "format": fmt,
        "format_label": format_label,
        "duration_sec": duration,
        "minutes": duration / 60,
        "word_target": word_target,
        "word_min": int(word_target * 0.8),
        "word_max": int(word_target * 1.1),
        "scene_min": scene_target,
        "scene_max": scene_target + 1,
        "orientation_rule": orientation_rule,
    }
