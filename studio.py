#!/usr/bin/env python3
"""
AI Shorts Studio — interactive, prompt-driven video creation.

    python studio.py

Walks you through:
  1. Mode      — movie (topic → video) or director (your screenplay + music → video)
  2. Inputs    — topic, or screenplay file + music file (+ narration choice)
  3. Style     — image style for all generated visuals
then runs the pipeline and prints the final video path.
"""

import os
import sys
import yaml
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

MODES = [
    {
        "key": "movie",
        "name": "AutoPilot",
        "info": "Type an idea. Get a finished video — research, script, visuals, "
                "voiceover and captions, all on autopilot.",
    },
    {
        "key": "director",
        "name": "Director's Cut",
        "info": "Your screenplay. Your soundtrack. We bring the visuals — provide "
                "a screenplay text file (scene descriptions, durations, transitions, "
                "optional narration lines) and a music/audio file; AI generates the "
                "scenes, applies your transitions, and lays your music over the video.",
    },
]

FORMATS = [
    {
        "key": "short",
        "name": "Short (~60 seconds)",
        "info": "Vertical 9:16 — YouTube Shorts, Reels, TikTok.",
    },
    {
        "key": "long",
        "name": "Long-form (up to 5 minutes)",
        "info": "Landscape 16:9 — regular YouTube video with chapters and end credits.",
    },
]

LONG_DIMENSIONS = (1920, 1080)   # long-form is landscape; shorts keep config's 9:16

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}


# ── Prompt helpers ────────────────────────────────────────────────────────────

def _choose(title: str, options: list[tuple[str, str]]) -> int:
    """Numbered menu; returns the chosen index."""
    print(f"\n{title}")
    for i, (label, info) in enumerate(options, 1):
        print(f"  {i}. {label}")
        if info:
            print(f"     {info}")
    while True:
        raw = input(f"\nEnter choice [1-{len(options)}]: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return int(raw) - 1
        print(f"  Please enter a number between 1 and {len(options)}.")


def _ask_text(prompt: str) -> str:
    while True:
        value = input(f"\n{prompt}: ").strip()
        if value:
            return value
        print("  This cannot be empty.")


def _ask_file(prompt: str, extensions: set[str] | None = None) -> Path:
    while True:
        raw = input(f"\n{prompt}: ").strip().strip("'\"")
        path = Path(raw).expanduser()
        if not path.is_file():
            print(f"  File not found: {path}")
            continue
        if extensions and path.suffix.lower() not in extensions:
            print(f"  Expected one of: {', '.join(sorted(extensions))}")
            continue
        return path


def _ask_yes_no(prompt: str) -> bool:
    while True:
        raw = input(f"\n{prompt} [y/n]: ").strip().lower()
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print("  Please answer y or n.")


def _ask_minutes(max_minutes: int) -> int:
    """Ask tentative video length; returns seconds."""
    while True:
        raw = input(f"\nTentative video length in minutes [1-{max_minutes}]: ").strip()
        try:
            minutes = float(raw)
        except ValueError:
            print("  Please enter a number.")
            continue
        if 1 <= minutes <= max_minutes:
            return int(minutes * 60)
        print(f"  Please enter between 1 and {max_minutes} minutes.")


def _ask_credits() -> list[dict]:
    """Collect end-card credits as role/name pairs."""
    print("\nEnd credits — add one entry per line (e.g. role 'Directed by', name 'A. Kumar').")
    print("Press Enter on an empty role when you're done.")
    credits: list[dict] = []
    while True:
        role = input(f"  Credit role #{len(credits) + 1} (empty to finish): ").strip()
        if not role:
            break
        name = input(f"  Name for '{role}': ").strip()
        if name:
            credits.append({"role": role, "name": name})
    if credits:
        print(f"  {len(credits)} credit line(s) added.")
    return credits


def _confirm_summary(rows: list[tuple[str, str]]) -> bool:
    print("\n" + "-" * 60)
    print("REVIEW YOUR VIDEO")
    for label, value in rows:
        print(f"  {label:<14} {value}")
    print("-" * 60)
    return _ask_yes_no("Start generating?")


def _ping_llm(cfg: dict, agent_name: str):
    """Fail fast on bad credentials before the expensive pipeline starts."""
    from providers.llm_factory import get_llm
    try:
        get_llm(cfg["agents"][agent_name]).invoke("Reply with the single word: ok")
    except Exception as e:
        print(f"\nError: LLM provider check failed — {e}")
        print("Verify the API key in your .env file.")
        sys.exit(1)


# ── Setup ────────────────────────────────────────────────────────────────────

def _load_config() -> dict:
    with open("config/config.yaml") as f:
        return yaml.safe_load(f)


def _check_api_keys(cfg: dict, agent_names: list[str]):
    env_var = {"groq": "GROQ_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "google": "GOOGLE_API_KEY"}
    providers = {
        cfg["agents"][name]["provider"]
        for name in agent_names
        if name in cfg.get("agents", {})
    }
    if cfg.get("image_generation", {}).get("provider") == "google":
        providers.add("google")
    missing = sorted({env_var[p] for p in providers if p in env_var and not os.environ.get(env_var[p])})
    if missing:
        print(f"\nError: missing environment variables: {', '.join(missing)}")
        print("Copy .env.example to .env and fill in your API keys.")
        sys.exit(1)


def _choose_style(cfg: dict, allow_auto: bool) -> str:
    """Return the chosen art-style phrase ('' means let AI decide)."""
    styles = cfg.get("image_styles", {})
    options: list[tuple[str, str]] = []
    keys: list[str | None] = []
    if allow_auto:
        options.append(("Auto (recommended)", "Let AI pick the style that best fits the content."))
        keys.append(None)
    for name, phrase in styles.items():
        options.append((name.replace("_", " ").title(), phrase))
        keys.append(name)
    idx = _choose("How should the images look?", options)
    key = keys[idx]
    return styles[key] if key else ""


def _slug(name: str) -> str:
    return name[:30].lower().replace(" ", "_").replace("/", "_")


def _run_pipeline(pipeline, initial: dict, step_labels: dict[str, str],
                  llm_call_labels: list[str] | None = None) -> dict:
    from main import _merge, print_token_summary

    state = dict(initial)
    for event in pipeline.stream(initial):
        for node_name, node_output in event.items():
            print(f"[{node_name}] {step_labels.get(node_name, node_name)}")
            if isinstance(node_output, dict):
                _merge(state, node_output)

    print_token_summary(llm_call_labels)
    return state


def _print_outcome(state: dict):
    print("\n" + "=" * 60)
    if state.get("video_path"):
        print("DONE — your video is ready:")
        print(f"  {state['video_path']}")
    else:
        print("FAILED — no video was produced.")
    if state.get("output_dir"):
        print(f"  Artifacts: {state['output_dir']}/")
    if state.get("errors"):
        print("\nWarnings/errors:")
        for err in state["errors"]:
            print(f"  ⚠  {err}")
    print("=" * 60)


# ── Modes ────────────────────────────────────────────────────────────────────

def run_movie_mode(cfg: dict):
    _check_api_keys(cfg, ["research", "script", "quality_gate", "screenplay",
                          "image_prompts", "metadata"])

    topic = _ask_text("What is your video about? (topic)")

    fmt_idx = _choose(
        "What are we making?",
        [(f["name"], f["info"]) for f in FORMATS],
    )
    video_format = FORMATS[fmt_idx]["key"]

    credits: list[dict] = []
    if video_format == "long":
        max_minutes = cfg.get("video", {}).get("max_long_minutes", 5)
        target_duration = _ask_minutes(max_minutes)
        credits = _ask_credits()
        cfg["video"]["width"], cfg["video"]["height"] = LONG_DIMENSIONS
    else:
        target_duration = 60

    art_style = _choose_style(cfg, allow_auto=True)

    music_idx = _choose(
        "Background music under the voiceover?",
        [("Soft ambient bed (Recommended)", "Auto-generated to match the video's mood — free, no files needed."),
         ("My own music file", "Provide an audio file; mixed under the narration."),
         ("None", "Voiceover only.")],
    )
    music_path, music_bed = "", ""
    if music_idx == 0:
        music_bed = "auto"
    elif music_idx == 1:
        music_path = str(_ask_file("Path to your music/audio file", AUDIO_EXTENSIONS))

    if not _confirm_summary([
        ("Mode:",     "AutoPilot"),
        ("Topic:",    topic),
        ("Format:",   f"{FORMATS[fmt_idx]['name']}  (~{target_duration // 60} min)"
                      if video_format == "long" else FORMATS[fmt_idx]["name"]),
        ("Style:",    art_style or "Auto (AI decides)"),
        ("Music:",    "ambient bed (auto)" if music_bed else (music_path or "none")),
        ("Credits:",  f"{len(credits)} line(s)" if credits else "none"),
    ]):
        print("Cancelled.")
        return

    _ping_llm(cfg, "research")

    from graph.pipeline import build_pipeline
    from main import print_results

    initial = {
        "topic": topic,
        "cfg": cfg,
        "mode": "movie",
        "video_format": video_format,
        "target_duration_sec": target_duration,
        "credits": credits,
        "music_path": music_path,
        "music_bed": music_bed,
        "art_style_override": art_style,
        "errors": [],
        "generated_images": [],
        "scene_plans": [],
        "image_prompts": [],
        "scene_audios": [],
        "metadata": {},
    }

    print(f'\nGenerating Short for: "{topic}"')
    labels = {
        "research":     "Researching topic...",
        "script":       "Writing script...",
        "quality_gate": "Checking quality...",
        "screenplay":   "Planning screenplay...",
        "image_prompt": "Building image prompts...",
        "image_gen":    "Generating images...",
        "voiceover":    "Synthesising voiceover...",
        "metadata":     "Generating metadata...",
        "stitch":       "Stitching video...",
        "output":       "Saving outputs...",
    }
    state = _run_pipeline(
        build_pipeline(), initial, labels,
        llm_call_labels=["credential_ping", "research", "script", "quality_gate",
                         "screenplay", "image_prompt", "metadata"],
    )
    print_results(state)
    _print_outcome(state)


def run_director_mode(cfg: dict):
    _check_api_keys(cfg, ["screenplay_parser", "screenplay", "image_prompts"])

    screenplay_path = _ask_file("Path to your screenplay text file")
    screenplay_text = screenplay_path.read_text(encoding="utf-8")
    music_path = _ask_file("Path to your music/audio file", AUDIO_EXTENSIONS)
    narration = _ask_yes_no(
        "Speak the screenplay's narration lines over the music? "
        "(y = TTS voiceover + captions with music underneath, n = music only)"
    )

    fmt_idx = _choose(
        "Video orientation?",
        [("Vertical 9:16", "Shorts, Reels, TikTok."),
         ("Landscape 16:9", "Regular YouTube video.")],
    )
    video_format = "short" if fmt_idx == 0 else "long"
    if video_format == "long":
        cfg["video"]["width"], cfg["video"]["height"] = LONG_DIMENSIONS

    credits: list[dict] = []
    if _ask_yes_no("Add end credits? (rolled as a card after the last scene)"):
        credits = _ask_credits()

    art_style = _choose_style(cfg, allow_auto=False)

    if not _confirm_summary([
        ("Mode:",       "Director's Cut"),
        ("Screenplay:", str(screenplay_path)),
        ("Music:",      str(music_path)),
        ("Narration:",  "TTS over music" if narration else "music only"),
        ("Format:",     "Vertical 9:16" if video_format == "short" else "Landscape 16:9"),
        ("Style:",      art_style),
        ("Credits:",    f"{len(credits)} line(s)" if credits else "none"),
    ]):
        print("Cancelled.")
        return

    _ping_llm(cfg, "screenplay_parser")

    from graph.director_pipeline import build_director_pipeline

    initial = {
        "topic": _slug(screenplay_path.stem),
        "cfg": cfg,
        "mode": "director",
        "video_format": video_format,
        "credits": credits,
        "art_style_override": art_style,
        "screenplay_text": screenplay_text,
        "music_path": str(music_path),
        "narration_enabled": narration,
        "errors": [],
        "generated_images": [],
        "scene_plans": [],
        "image_prompts": [],
        "scene_audios": [],
        "metadata": {},
    }

    print(f'\nDirecting: "{screenplay_path.stem}"  (music: {music_path.name})')
    labels = {
        "parse_screenplay": "Parsing screenplay...",
        "image_prompt":     "Building image prompts...",
        "image_gen":        "Generating images...",
        "voiceover":        "Synthesising narration...",
        "stitch":           "Stitching video with your music...",
        "output":           "Saving outputs...",
    }
    state = _run_pipeline(
        build_director_pipeline(narration=narration), initial, labels,
        # ping + director-pipeline LLM call order (for the token summary)
        llm_call_labels=["credential_ping", "screenplay_parser", "image_prompt"],
    )
    _print_outcome(state)


def main():
    print("=" * 60)
    print("  AI SHORTS STUDIO")
    print("=" * 60)

    cfg = _load_config()

    idx = _choose(
        "Select a mode:",
        [(m["name"], m["info"]) for m in MODES],
    )
    mode = MODES[idx]["key"]

    if mode == "movie":
        run_movie_mode(cfg)
    else:
        run_director_mode(cfg)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        sys.exit(1)
