"""
Renderer abstraction — video assembly backends.

A renderer receives a fully-resolved RenderSpec (scenes with images, durations,
transitions, optional per-scene voiceover + word timings, optional background
music) and produces the final video file. Swapping the assembly technology
(moviepy, raw ffmpeg, Remotion, ...) means adding one subclass and registering
it — no agent or pipeline changes.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class SceneSpec:
    scene_id: int
    image_path: str
    duration: float                     # final seconds on screen
    transition_in: str = "dissolve"     # dissolve|cut|fade|zoom_in|zoom_out
    audio_path: str | None = None       # per-scene voiceover (None = silent scene)
    word_timings: list[dict] = field(default_factory=list)  # [{word,start,end}] relative to scene start; empty = no captions
    motion: bool = True                 # Ken Burns zoom/drift (False = static, e.g. credits card)
    roll: bool = False                  # scroll a taller-than-frame image bottom-to-top (rolling credits)


@dataclass
class RenderSpec:
    scenes: list[SceneSpec]
    output_path: str
    width: int = 1080
    height: int = 1920
    fps: int = 30
    fade_duration: float = 0.4
    caption_font_size: int = 58
    music_path: str | None = None       # background track, trimmed/looped to video length
    music_volume: float = 1.0           # 1.0 when music-only; lower (e.g. 0.25) under voiceover
    motion: bool = True                 # master switch for Ken Burns motion (config video.motion)


class VideoRenderer(ABC):
    """One video assembly backend."""

    @abstractmethod
    def render(self, spec: RenderSpec) -> str:
        """Assemble the video and return the output path."""


_REGISTRY: dict[str, type[VideoRenderer]] = {}


def register_renderer(name: str):
    def _wrap(cls: type[VideoRenderer]) -> type[VideoRenderer]:
        _REGISTRY[name.lower()] = cls
        return cls
    return _wrap


def get_renderer(name: str) -> VideoRenderer:
    key = name.lower()
    if key not in _REGISTRY:
        # Import built-ins lazily so registration happens on first use
        if key == "moviepy":
            from renderers import moviepy_renderer  # noqa: F401
    if key not in _REGISTRY:
        raise ValueError(
            f"Unknown renderer '{name}'. Available: {', '.join(sorted(_REGISTRY)) or 'moviepy'}"
        )
    return _REGISTRY[key]()
