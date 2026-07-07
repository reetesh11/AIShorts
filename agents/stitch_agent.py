"""
Stitch Agent — builds a RenderSpec from pipeline state and delegates video
assembly to the configured renderer (config: video.renderer, default moviepy).

Scene timing:
- With voiceover audio (movie mode, or director mode with narration):
  each scene lasts as long as its audio; background music, if any, is
  mixed underneath at a reduced volume.
- Music only (director mode without narration): screenplay duration hints
  are treated as weights and scaled so the video exactly fits the music.
"""

import re
import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

from graph.state import ShortsState
from renderers import RenderSpec, SceneSpec, get_renderer

_MIN_SCENE_SECONDS = 1.5
_DEFAULT_BG_MUSIC_VOLUME = 0.25
_CREDITS_MAX_SECONDS = 12.0

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)")

_FONT_PATHS = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def _credits_font(size: int) -> ImageFont.FreeTypeFont:
    for path in _FONT_PATHS:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    return ImageFont.load_default()


def _build_credits_card(credits: list[dict], width: int, height: int, out_path: Path,
                        roll: bool = False) -> str:
    """Render end credits: role in small caps, name below, centred.
    roll=True produces a tall canvas (blank screen above and below the text)
    that the renderer scrolls bottom-to-top, movie style."""
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    role_font = _credits_font(max(height // 40, 22))
    name_font = _credits_font(max(height // 26, 34))

    entry_gap = int(height * 0.035)
    entries = []
    total_h = 0
    for c in credits:
        role = c.get("role", "").upper()
        name = c.get("name", "")
        rb = probe.textbbox((0, 0), role, font=role_font)
        nb = probe.textbbox((0, 0), name, font=name_font)
        eh = (rb[3] - rb[1]) + int(height * 0.008) + (nb[3] - nb[1])
        entries.append((role, name, rb, nb, eh))
        total_h += eh + entry_gap
    total_h -= entry_gap if entries else 0

    canvas_h = (height + total_h + height) if roll else height
    img = Image.new("RGB", (width, canvas_h), (10, 10, 12))
    draw = ImageDraw.Draw(img)

    y = height if roll else (height - total_h) // 2
    for role, name, rb, nb, eh in entries:
        draw.text(((width - (rb[2] - rb[0])) // 2, y), role,
                  font=role_font, fill=(160, 160, 165))
        y += (rb[3] - rb[1]) + int(height * 0.008)
        draw.text(((width - (nb[2] - nb[0])) // 2, y), name,
                  font=name_font, fill=(245, 245, 245))
        y += (nb[3] - nb[1]) + entry_gap

    img.save(out_path)
    return str(out_path)


def _ensure_wav(music_path: str, output_dir: Path) -> str:
    """Transcode the music to PCM WAV before moviepy touches it — compressed
    formats (notably HE-AAC .m4a) decode unreliably through moviepy's reader."""
    if music_path.lower().endswith(".wav"):
        return music_path
    wav_path = output_dir / "music_src.wav"
    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [ffmpeg_bin, "-y", "-i", music_path, "-ac", "2", "-ar", "44100", str(wav_path)],
        check=True, capture_output=True,
    )
    return str(wav_path)


def _probe_duration(audio_path: str) -> float:
    """Read a media file's duration via ffmpeg (renderer-agnostic)."""
    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [ffmpeg_bin, "-i", audio_path, "-f", "null", "-"],
        capture_output=True, text=True,
    )
    m = _DURATION_RE.search(proc.stderr)
    if not m:
        raise RuntimeError(f"could not read duration of {audio_path}")
    h, mn, s = m.groups()
    return int(h) * 3600 + int(mn) * 60 + float(s)


def _fit_durations_to_music(scene_plans: list[dict], music_duration: float) -> list[float]:
    """Scale screenplay duration hints (as weights) so scenes fill the music exactly."""
    hints = [max(float(s.get("duration_hint") or 0), 0) for s in scene_plans]
    if not any(hints):
        hints = [1.0] * len(scene_plans)
    scale = music_duration / sum(hints)
    durations = [max(h * scale, _MIN_SCENE_SECONDS) for h in hints]
    # Flooring short scenes can overshoot the music — renormalise the rest
    overshoot = sum(durations) - music_duration
    if overshoot > 0:
        adjustable = [i for i, d in enumerate(durations) if d > _MIN_SCENE_SECONDS]
        pool = sum(durations[i] - _MIN_SCENE_SECONDS for i in adjustable)
        if pool > 0:
            for i in adjustable:
                share = (durations[i] - _MIN_SCENE_SECONDS) / pool
                durations[i] -= min(overshoot * share, durations[i] - _MIN_SCENE_SECONDS)
    return durations


def stitch_node(state: ShortsState) -> dict:
    cfg     = state["cfg"]
    vid_cfg = cfg["video"]

    images       = state.get("generated_images", [])
    scene_audios = state.get("scene_audios", [])
    scene_plans  = state.get("scene_plans", [])
    music_path   = state.get("music_path", "") or None
    topic_slug   = state["topic"][:30].lower().replace(" ", "_").replace("/", "_")

    output_dir  = Path(vid_cfg["output_dir"]) / topic_slug
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = str(output_dir / "short.mp4")

    if not images:
        return {"errors": ["stitch_agent: no generated images"], "video_path": ""}
    if not scene_audios and not music_path:
        return {"errors": ["stitch_agent: no scene audios and no music track"], "video_path": ""}

    transition_map = {s["scene_id"]: s.get("transition_in", "dissolve") for s in scene_plans}

    credits = state.get("credits") or []
    credits_duration = min(3.0 + 1.5 * len(credits), _CREDITS_MAX_SECONDS) if credits else 0.0

    try:
        print("  Stitching video...")
        if music_path:
            music_path = _ensure_wav(music_path, output_dir)
        scenes: list[SceneSpec] = []

        if scene_audios:
            # Voiceover drives timing (images and audios are both ordered by scene_id)
            plan_map = {p["scene_id"]: p for p in scene_plans}
            for img_path, sa in zip(images, scene_audios):
                # A scene may have no narration lines — silent scene, screenplay timing
                has_audio = sa["duration"] > 0 and Path(sa["audio_path"]).is_file()
                if has_audio:
                    duration = sa["duration"]
                else:
                    plan = plan_map.get(sa["scene_id"], {})
                    duration = max(float(plan.get("duration_hint") or 0), _MIN_SCENE_SECONDS)
                scenes.append(SceneSpec(
                    scene_id=sa["scene_id"],
                    image_path=img_path,
                    duration=duration,
                    transition_in=transition_map.get(sa["scene_id"], "dissolve"),
                    audio_path=sa["audio_path"] if has_audio else None,
                    word_timings=sa["word_timings"] if has_audio else [],
                ))
        else:
            # Music only — fit screenplay duration hints to the track length,
            # reserving room for the credits card so it plays over the music too
            music_duration = _probe_duration(music_path)
            plans = scene_plans[: len(images)]
            fit_target = max(music_duration - credits_duration,
                             _MIN_SCENE_SECONDS * len(plans))
            durations = _fit_durations_to_music(plans, fit_target)
            for img_path, plan, duration in zip(images, plans, durations):
                scenes.append(SceneSpec(
                    scene_id=plan["scene_id"],
                    image_path=img_path,
                    duration=duration,
                    transition_in=plan.get("transition_in", "dissolve"),
                ))

        if credits:
            card_path = _build_credits_card(
                credits, vid_cfg["width"], vid_cfg["height"],
                output_dir / "credits.png", roll=True,
            )
            scenes.append(SceneSpec(
                scene_id=(scenes[-1].scene_id + 1) if scenes else 1,
                image_path=card_path,
                duration=credits_duration,
                transition_in="fade",
                motion=False,
                roll=True,
            ))

        # Auto-generated ambient bed (AutoPilot opt-in) — sized to the final cut
        if not music_path and state.get("music_bed") == "auto" and scene_audios:
            from agents.music_bed import generate_music_bed, mood_from_scene_plans
            mood = mood_from_scene_plans(scene_plans)
            total = sum(s.duration for s in scenes)
            print(f"  Generating ambient music bed ({mood})...")
            music_path = generate_music_bed(mood, total + 1, output_dir / "music_bed.wav")

        music_volume = 1.0
        if music_path and scene_audios:
            music_volume = cfg.get("music", {}).get("bg_volume", _DEFAULT_BG_MUSIC_VOLUME)

        spec = RenderSpec(
            scenes=scenes,
            output_path=output_path,
            width=vid_cfg["width"],
            height=vid_cfg["height"],
            fps=vid_cfg.get("fps", 30),
            fade_duration=vid_cfg.get("fade_duration", 0.4),
            caption_font_size=vid_cfg.get("caption_font_size", 58),
            music_path=music_path,
            music_volume=music_volume,
            motion=vid_cfg.get("motion", True),
        )

        renderer = get_renderer(vid_cfg.get("renderer", "moviepy"))
        video_path = renderer.render(spec)
        print(f"  Video saved: {video_path}")

        result: dict = {"video_path": video_path}
        target = state.get("target_duration_sec") or 0
        if target:
            actual = _probe_duration(video_path)
            if actual < target * 0.6:
                result["errors"] = [
                    f"stitch_agent: video is {actual:.0f}s but the target was ~{target}s — "
                    f"the script likely ran short"
                ]
        return result

    except Exception as e:
        return {"errors": [f"stitch_agent: {e}"], "video_path": ""}
