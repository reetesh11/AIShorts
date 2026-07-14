"""
MoviepyRenderer — assembles the final 9:16 MP4 with moviepy 1.x.

Handles per-scene transitions, optional per-scene voiceover with karaoke
captions, and an optional background music track (trimmed or looped to the
video length, with a fade-out).
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from renderers.base import RenderSpec, SceneSpec, VideoRenderer, register_renderer

_FONT_PATHS = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]

_font_cache: dict[int, ImageFont.FreeTypeFont] = {}

_MUSIC_FADEOUT = 1.5  # seconds


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    if size in _font_cache:
        return _font_cache[size]
    for path in _FONT_PATHS:
        try:
            f = ImageFont.truetype(path, size)
            _font_cache[size] = f
            return f
        except Exception:
            pass
    return ImageFont.load_default()


def _build_chunks(word_timings: list[dict], chunk_size: int = 4) -> list[dict]:
    chunks = []
    for i in range(0, len(word_timings), chunk_size):
        group = word_timings[i: i + chunk_size]
        chunks.append({
            "words":       [w["word"] for w in group],
            "word_starts": [w["start"] for w in group],
            "start":       group[0]["start"],
            "end":         group[-1]["end"],
        })
    return chunks


def _chunk_at(t: float, chunks: list[dict]) -> tuple[list[str], int]:
    for chunk in chunks:
        if chunk["start"] <= t <= chunk["end"] + 0.45:
            active = 0
            for j, ws in enumerate(chunk["word_starts"]):
                if ws <= t:
                    active = j
            return chunk["words"], active
    return [], -1


def _render_caption(frame: np.ndarray, words: list[str], active_idx: int,
                    font_size: int, width: int, height: int) -> np.ndarray:
    if not words:
        return frame
    img  = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)

    space_w    = draw.textbbox((0, 0), " ", font=font)[2]
    word_widths = [draw.textbbox((0, 0), w, font=font)[2] for w in words]
    total_w    = sum(word_widths) + space_w * (len(words) - 1)
    max_w      = width - 80

    if total_w <= max_w:
        lines = [list(range(len(words)))]
    else:
        mid   = (len(words) + 1) // 2
        lines = [list(range(mid)), list(range(mid, len(words)))]

    line_h   = int(font_size * 1.35)
    base_y   = int(height * 0.76) - (len(lines) * line_h) // 2

    for li, indices in enumerate(lines):
        line_w = sum(word_widths[i] for i in indices) + space_w * (len(indices) - 1)
        x = (width - line_w) // 2
        y = base_y + li * line_h
        for j, wi in enumerate(indices):
            color = (255, 230, 0) if wi == active_idx else (255, 255, 255)
            draw.text((x, y), words[wi], font=font, fill=color,
                      stroke_width=3, stroke_fill="black")
            x += word_widths[wi] + (space_w if j < len(indices) - 1 else 0)

    return np.array(img)


def _resize_to_portrait(img_path: str, width: int, height: int) -> str:
    img = Image.open(img_path).convert("RGB")
    ir, tr = img.width / img.height, width / height
    if ir > tr:
        nw, nh = int(img.width * height / img.height), height
    else:
        nw, nh = width, int(img.height * width / img.width)
    img = img.resize((nw, nh), Image.LANCZOS)
    l = (img.width - width) // 2
    t = (img.height - height) // 2
    img = img.crop((l, t, l + width, t + height))
    out = str(Path(img_path).parent / f"r_{Path(img_path).name}")
    img.save(out)
    return out


def _make_caption_processor(chunks: list[dict], font_size: int, w: int, h: int):
    # word timings are scene-local, matching moviepy's clip-local t
    def process(get_frame, t):
        frame = get_frame(t)
        words, active = _chunk_at(t, chunks)
        return _render_caption(frame, words, active, font_size, w, h)
    return process


def _make_roll_frame_fn(img_path: str, w: int, h: int, duration: float):
    """Scroll a taller-than-frame image upward through the frame (rolling credits)."""
    img = Image.open(img_path).convert("RGB")
    if img.width != w:
        img = img.resize((w, int(img.height * w / img.width)), Image.LANCZOS)
    span = max(img.height - h, 0)

    def make_frame(t):
        p = min(max(t / duration, 0.0), 1.0) if duration > 0 else 0.0
        y = int(span * p)
        return np.array(img.crop((0, y, w, y + h)))

    return make_frame


_MOTION_MAX_ZOOM = 1.12   # head-room the source is upscaled by for zoom/pan
_DRIFT_SPAN = (1.02, 1.09)


def _make_motion_frame_fn(img_path: str, w: int, h: int,
                          transition: str, scene_index: int, duration: float):
    """Ken Burns: animate a crop window over an upscaled still.
    zoom_in/zoom_out honour the screenplay; other scenes get a gentle
    alternating drift so no frame is ever static."""
    big_w, big_h = int(w * _MOTION_MAX_ZOOM), int(h * _MOTION_MAX_ZOOM)
    big = Image.open(img_path).convert("RGB").resize((big_w, big_h), Image.LANCZOS)

    lo, hi = _DRIFT_SPAN
    if transition == "zoom_in":
        s0, s1 = _MOTION_MAX_ZOOM, 1.0
    elif transition == "zoom_out":
        s0, s1 = 1.0, _MOTION_MAX_ZOOM
    elif scene_index % 2 == 0:
        s0, s1 = lo, hi
    else:
        s0, s1 = hi, lo

    def make_frame(t):
        p = min(max(t / duration, 0.0), 1.0) if duration > 0 else 0.0
        p = p * p * (3 - 2 * p)             # smoothstep ease in-out
        s = s0 + (s1 - s0) * p              # window scale: s=1 → tightest crop (max zoom)
        win_w = min(int(w * s), big_w)
        win_h = min(int(h * s), big_h)
        x = (big_w - win_w) // 2
        y = (big_h - win_h) // 2
        frame = big.crop((x, y, x + win_w, y + win_h)).resize((w, h), Image.BILINEAR)
        return np.array(frame)

    return make_frame


@register_renderer("moviepy")
class MoviepyRenderer(VideoRenderer):

    def render(self, spec: RenderSpec) -> str:
        from moviepy.editor import (
            AudioFileClip, CompositeAudioClip, ImageClip, VideoClip,
            concatenate_audioclips, concatenate_videoclips,
        )
        from moviepy.audio.fx.all import audio_fadeout, volumex

        output_dir = Path(spec.output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)

        resized = [s.image_path if s.roll                      # rolling canvases keep their height
                   else _resize_to_portrait(s.image_path, spec.width, spec.height)
                   for s in spec.scenes]

        clips = []
        for i, (scene, img_path) in enumerate(zip(spec.scenes, resized)):
            if scene.roll:
                clip = VideoClip(
                    _make_roll_frame_fn(img_path, spec.width, spec.height, scene.duration),
                    duration=scene.duration,
                )
            elif spec.motion and scene.motion:
                clip = VideoClip(
                    _make_motion_frame_fn(img_path, spec.width, spec.height,
                                          scene.transition_in, i, scene.duration),
                    duration=scene.duration,
                )
            else:
                clip = ImageClip(img_path).set_duration(scene.duration)

            if scene.word_timings:
                chunks = _build_chunks(scene.word_timings, chunk_size=4)
                clip = clip.fl(_make_caption_processor(
                    chunks, spec.caption_font_size, spec.width, spec.height,
                ))

            if i > 0 and scene.transition_in in ("dissolve", "fade"):
                clip = clip.crossfadein(spec.fade_duration)

            if scene.audio_path:
                clip = clip.set_audio(AudioFileClip(scene.audio_path))
            clips.append(clip)

        video = concatenate_videoclips(
            clips,
            padding=-spec.fade_duration,
            method="compose",
        )

        if spec.music_path:
            music = AudioFileClip(spec.music_path)
            if music.duration < video.duration:
                loops = int(video.duration // music.duration) + 1
                music = concatenate_audioclips([music] * loops)
            music = music.subclip(0, video.duration)
            music = volumex(music, spec.music_volume)
            music = audio_fadeout(music, min(_MUSIC_FADEOUT, video.duration))

            if video.audio is not None:
                video = video.set_audio(CompositeAudioClip([music, video.audio]))
            else:
                video = video.set_audio(music)

        video.write_videofile(
            spec.output_path,
            fps=spec.fps,
            codec="libx264",
            audio_codec="aac",
            temp_audiofile=str(output_dir / "temp_audio.m4a"),
            remove_temp=True,
            verbose=False,
            logger=None,
        )
        return spec.output_path
