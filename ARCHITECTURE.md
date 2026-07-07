# Agentic Architecture — AI Shorts Studio

## Overview

The system is a **sequential multi-agent pipeline** built on LangGraph. Each agent is a pure function that reads from a shared state dict and returns a partial update. No agent modifies state directly — updates are merged by the graph runtime after each node completes.

There are two entry pipelines, selected interactively by `studio.py` (or AutoPilot via `main.py`):

- **AutoPilot** (`graph/pipeline.py`) — a topic string enters; AI researches, scripts, and storyboards everything.
- **Director's Cut** (`graph/director_pipeline.py`) — the user supplies a free-form screenplay text file and a music track; a parser agent replaces the research/script/screenplay agents, and the user's music becomes the soundtrack:

```
parse_screenplay → image_prompt → image_gen [→ voiceover] → stitch → output
```

In both modes the user picks the image style up front (`image_styles` presets in config); the choice is carried as `art_style_override` and enforced across all image prompts. Video assembly is delegated to a pluggable renderer layer (`renderers/`).

### Video formats

The studio asks whether the video is a **Short** (~60s, vertical 9:16) or **long-form** (tentative minutes, capped at `video.max_long_minutes`, landscape 1920×1080). `agents/format_spec.py` converts the choice into shared targets consumed by the text agents — script word range (~150 words/min), quality-gate approval range, scene count (~1 scene per 12s), research depth, and the image-prompt orientation rule. Long-form videos can carry **end credits**: role/name pairs collected in the studio, rendered by `stitch_agent` as a fade-in card appended after the last scene (in music-only Director's Cut runs the scene fitting reserves time so the credits play over the music).

---

## Pipeline (AutoPilot)

```mermaid
flowchart TD
    TOPIC(["📝 Topic String"])
    OUTPUT(["🎬 short.mp4 + description.md + meta.json"])

    subgraph TEXT ["LLM — Text Agents"]
        direction TB
        A["🔍 research_agent\nGroq llama-3.3-70b · temp 0.3"]
        B["✍️ script_agent\nGroq llama-3.3-70b · temp 0.7"]
        C["✅ quality_gate_agent\nGroq llama-3.1-8b · temp 0.2"]
        D["🎬 screenplay_agent\nGroq llama-3.3-70b · temp 0.6"]
        E["🖼️ image_prompt_agent\nGroq llama-3.3-70b · temp 0.8"]
    end

    subgraph MEDIA ["Media Generation"]
        direction TB
        F["⚡ image_gen_agent\nPollinations FLUX · ThreadPoolExecutor ×3"]
        G["🎙️ voiceover_agent\nedge-tts Azure Neural · asyncio.gather"]
        H["📊 metadata_agent\nGroq llama-3.1-8b · temp 0.9"]
    end

    subgraph ASSEMBLE ["Assembly & Output"]
        direction TB
        I["🎞️ stitch_agent\nRenderSpec → renderer (moviepy default)"]
        J["💾 output_agent\ndescription.md · meta.json"]
    end

    TOPIC --> A --> B --> C --> D --> E
    E --> F --> G --> H --> I --> J --> OUTPUT

    style TEXT fill:#1e3a5f,stroke:#4a90d9,color:#fff
    style MEDIA fill:#1e4a2e,stroke:#4a9d5e,color:#fff
    style ASSEMBLE fill:#4a2e1e,stroke:#9d6a4a,color:#fff
    style TOPIC fill:#2a2a2a,stroke:#888,color:#fff
    style OUTPUT fill:#2a2a2a,stroke:#888,color:#fff
```

> **Why sequential and not parallel?** LangGraph's fan-in mechanism triggers a downstream node once per incoming edge. If parallel branches have unequal depths, the downstream node fires multiple times. Sequential sidesteps this entirely with no performance cost — the real bottleneck is image generation (network I/O), which is parallelised internally within the `image_gen` node using `ThreadPoolExecutor`.

---

## Agent Catalogue

### 1. `research_agent`
**Role:** Grounds the pipeline in facts. Prevents hallucinated scripts.

| | |
|---|---|
| **Model** | `llama-3.3-70b-versatile` (Groq) |
| **Inputs** | `topic`, `max_words` (config base, scaled up with video length, capped at 400) |
| **Outputs** | `research_summary`, `key_facts[]`, `target_audience`, `unique_angle` |
| **Technique** | Structured output via Pydantic (`ResearchResponse`) |

The agent is explicitly prompted to surface *surprising* facts and flag common misconceptions — both are strong predictors of retention in short-form video.

---

### 2. `script_agent`
**Role:** Writes the spoken script from research material.

| | |
|---|---|
| **Model** | `llama-3.3-70b-versatile` (Groq) |
| **Inputs** | `topic`, `target_audience`, `unique_angle`, `key_facts`, `research_summary` |
| **Outputs** | `hook`, `full_script`, `cta` |
| **Technique** | Structured output (`ScriptResponse`) |

The word target comes from `format_spec` (~150 words per minute of video — 120–165 for a Short, ~600–825 for a 5-minute long-form). Longer scripts are structured as chapters with a re-hook every 30–45 seconds. The hook, body, and CTA are returned as separate fields so downstream agents can reference them independently.

---

### 3. `quality_gate_agent`
**Role:** Scores the script before expensive downstream work begins.

| | |
|---|---|
| **Model** | `llama-3.1-8b-instant` (Groq) — fast scorer, no creativity needed |
| **Inputs** | `topic`, `hook`, `full_script`, `cta` |
| **Outputs** | `quality_approved`, `quality_notes`, (optionally) patched `hook` + `full_script` |
| **Technique** | Structured output with numeric scores (hook/pacing/CTA each 1–10) |

Approves if all scores ≥ 6 and the word count falls within the length-scaled window (±~15–35% around the `format_spec` word target). If `hook_score < 7`, the agent rewrites the hook and patches the first sentence of `full_script` automatically — no retry loop needed.

This is the only agent that **mutates** upstream state (`hook`, `full_script`).

---

### 4. `screenplay_agent`
**Role:** Translates the script into a cinematic scene-by-scene plan.

| | |
|---|---|
| **Model** | `llama-3.3-70b-versatile` (Groq) |
| **Inputs** | `research_summary`, `full_script` |
| **Outputs** | `art_style`, `scene_plans[]` |
| **Technique** | Structured output with nested Pydantic models (`ScreenplayResponse → ScenePlanModel → VoiceoverLineModel`) |

Produces the scene count requested by `format_spec` (~1 scene per 12s: 5–6 for a Short, ~25 for a 5-minute video). Each scene has:
- `image_description` — visual brief for the image generator
- `voiceover_lines[]` — text + emotional tone per line
- `transition_in` — dissolve / cut / fade / zoom_in / zoom_out
- `duration_hint` — target seconds

The `art_style` field (e.g. *"vibrant 3D cartoon"*) is locked here and enforced across all subsequent image prompts for visual consistency. When the user picked a style in the studio, `art_style_override` wins and the model is instructed to plan scenes in that exact style.

The agent also emits a **`recurring_character` sheet** — one precise visual description of the protagonist (colors, features) — which `image_prompt_agent` repeats verbatim in every prompt and `image_gen_agent` pairs with a run-constant seed, so the character looks the same in every scene.

---

### 5. `image_prompt_agent`
**Role:** Converts scene descriptions into detailed AI image generation prompts.

| | |
|---|---|
| **Model** | `llama-3.3-70b-versatile` (Groq) |
| **Inputs** | `art_style`, `scene_plans[]` |
| **Outputs** | `image_prompts[]` — each with `scene_id`, `prompt`, `style_type`, `width`, `height` |
| **Technique** | Structured output (`ImagePromptsResponse`) |

Exists as a separate agent from `screenplay_agent` intentionally: crafting FLUX/Imagen prompts is a different cognitive task from scene planning. The model is instructed to start every prompt with the exact `art_style` string to enforce visual consistency, and to compose for the format's orientation (portrait 9:16 for Shorts, landscape 16:9 for long-form) via `format_spec`.

---

### 6. `image_gen_agent`
**Role:** Generates one image per scene at the video's dimensions.

| | |
|---|---|
| **Provider** | Pollinations.ai (FLUX, free, no key) — or Google Imagen 3 |
| **Inputs** | `image_prompts[]`, video `width`/`height` from config |
| **Outputs** | `generated_images[]` — ordered list of absolute file paths |
| **Concurrency** | `ThreadPoolExecutor(max_workers=3)` with 2 s stagger between starts |

**Pollinations URL flags used:**
- `enhance=true` — auto-improves prompts via an LLM before generation
- `negative=...` — excludes text, watermarks, distortion, blurry content
- `seed=hash(prompt)` — deterministic output for the same prompt

Retry logic: exponential backoff on HTTP 429, up to 5 attempts.

---

### 7. `voiceover_agent`
**Role:** Synthesises per-scene audio with emotional tone modulation.

| | |
|---|---|
| **Provider** | Microsoft edge-tts (Azure Neural voices, free, no key) |
| **Inputs** | `scene_plans[]` (voiceover lines + tones) |
| **Outputs** | `scene_audios[]` — each with `audio_path`, `word_timings[]`, `duration` |
| **Concurrency** | `asyncio.gather` — all scenes synthesised in parallel |

Each voiceover line has an assigned tone (`excited`, `mysterious`, `dramatic`, `energetic`, `calm`, `warm`, `inspiring`). Tones map to TTS `rate` and `pitch` adjustments via `TONE_PROSODY`:

```python
TONE_PROSODY = {
    "excited":    ("+28%", "+10Hz"),
    "mysterious": ("-22%", "-5Hz"),
    "dramatic":   ("-12%", "-3Hz"),
    ...
}
```

Word timings are derived from `SentenceBoundary` events (Azure Neural voices do not emit `WordBoundary`). Words within a sentence are time-distributed proportionally by character count + punctuation weight.

---

### 8. `metadata_agent`
**Role:** Generates YouTube upload metadata.

| | |
|---|---|
| **Model** | `llama-3.1-8b-instant` (Groq) — fast, structured task |
| **Inputs** | `topic`, `target_audience`, `key_facts`, `hook`, `unique_angle` |
| **Outputs** | `metadata` dict: `title`, `title_options[3]`, `description`, `hashtags[]`, `thumbnail_prompt` |
| **Technique** | Structured output (`MetadataResponse`) |

---

### 9. `stitch_agent`
**Role:** Translates pipeline state into a `RenderSpec` and delegates assembly to the configured renderer.

| | |
|---|---|
| **Inputs** | `generated_images[]`, `scene_audios[]`, `scene_plans[]`, `music_path` |
| **Outputs** | `video_path` |

Scene timing rules:
- **Voiceover present** (AutoPilot, or Director's Cut with narration): each scene lasts as long as its audio; scenes without narration lines fall back to their screenplay `duration_hint`. Background music, if any, is mixed underneath at `music.bg_volume`.
- **Music only** (Director's Cut): screenplay `duration_hint`s are treated as weights and scaled so the video exactly fits the music track's length (probed via ffmpeg), with a minimum scene duration floor.
- **End credits**: when `credits[]` is present, a Pillow-rendered card (role in small caps, name below, centred) is appended as a final silent scene with a fade-in (2–8s depending on line count). In music-only runs the scene fitting reserves this time so the credits play over the music.

### Renderer layer (`renderers/`)

Video assembly is behind a `VideoRenderer` interface. A renderer receives a fully-resolved `RenderSpec` — scenes (image, duration, transition, optional voiceover + scene-local word timings) plus optional background music — and produces the MP4. Backends register with `@register_renderer("name")` and are selected via `video.renderer` in config.

`MoviepyRenderer` (default, moviepy 1.x + Pillow + NumPy):
- Images resized/cropped to the exact video dimensions preserving aspect ratio with a centre crop
- **Ken Burns motion** (`video.motion`): each scene animates a crop window over a 12%-upscaled still with smoothstep easing — `zoom_in`/`zoom_out` honour the screenplay, other scenes alternate a gentle drift; the credits card stays static
- Per-scene transitions: `dissolve`/`fade` use `crossfadein(0.4s)`; `cut` is an instant splice
- **Karaoke captions**: 4-word chunks rendered with Pillow at 76% height; the currently-spoken word is highlighted yellow, others white, all with black stroke for legibility
- Background music is looped or trimmed to the video length with a fade-out, and composited with per-scene voiceover when both exist

---

### 10. `output_agent`
**Role:** Persists human-readable artefacts alongside the video.

| | |
|---|---|
| **Inputs** | Full pipeline state |
| **Outputs** | `output_dir`, writes `description.md` and `meta.json` to disk |

`description.md` includes the full script, screenplay breakdown, image prompts used, research summary, and YouTube copy — everything needed to post the video without re-running the pipeline. Sections whose upstream agents didn't run (e.g. metadata and research in director mode) are omitted.

---

### 11. `screenplay_parser_agent` (Director's Cut)
**Role:** Faithfully parses the user's free-form screenplay into structured scene plans — a translator, not a writer.

| | |
|---|---|
| **Model** | `llama-3.3-70b-versatile` (Groq), temp 0.3 |
| **Inputs** | `screenplay_text`, `narration_enabled`, `art_style_override` |
| **Outputs** | `scene_plans[]`, `art_style` (from the user's style choice) |
| **Technique** | Structured output (`ScreenplayParseResponse`) |

Stated durations ("SCENE 2 (8s)") and transitions ("hard cut") are preserved exactly; narration lines are extracted only if the author wrote spoken lines, and dropped when the user opted for music-only.

---

## Shared State

All agents communicate through a single `ShortsState` TypedDict (defined in `graph/state.py`). LangGraph merges each agent's return dict into this shared state before the next node runs.

```
ShortsState
├── topic, cfg, mode                    ← immutable input (topic = project name in Director's Cut)
├── video_format, target_duration_sec   ← studio format choice (short | long)
├── art_style_override, credits[]       ← studio style + end-credit choices
├── screenplay_text, music_path,        ← Director's Cut inputs
│   narration_enabled
├── research_summary, key_facts,        ← research_agent
│   target_audience, unique_angle
├── hook, full_script, cta              ← script_agent (may be patched by quality_gate)
├── quality_approved, quality_notes     ← quality_gate_agent
├── art_style, scene_plans[]            ← screenplay_agent | screenplay_parser_agent
├── image_prompts[]                     ← image_prompt_agent
├── generated_images[]                  ← image_gen_agent
├── scene_audios[]                      ← voiceover_agent
├── metadata{}                          ← metadata_agent
├── video_path                          ← stitch_agent
├── output_dir                          ← output_agent
└── errors[]                            ← accumulated across all agents (operator.add)
```

The `errors` field uses `Annotated[list[str], operator.add]` so any agent can append errors without overwriting another agent's errors.

### State data flow

```mermaid
flowchart LR
    TOPIC(["topic\ncfg"])

    TOPIC --> RA["research_agent"]
    RA -->|"research_summary\nkey_facts\ntarget_audience\nunique_angle"| SA

    SA["script_agent"] -->|"hook\nfull_script\ncta"| QG

    QG{"quality_gate_agent\n(may patch hook\n+ full_script)"} -->|"quality_approved\nquality_notes\n± hook\n± full_script"| SCA

    SCA["screenplay_agent"] -->|"art_style\nscene_plans[ ]"| IPA

    IPA["image_prompt_agent"] -->|"image_prompts[ ]"| IGA

    IGA["image_gen_agent"] -->|"generated_images[ ]"| VA

    VA["voiceover_agent"] -->|"scene_audios[ ]\n(audio_path · word_timings · duration)"| MA

    MA["metadata_agent"] -->|"metadata{ }\n(title · description\nhashtags · thumbnail)"| ST

    ST["stitch_agent"] -->|"video_path"| OA

    OA["output_agent"] -->|"output_dir"| DONE(["📹 Done"])

    style QG fill:#4a2e1e,stroke:#9d6a4a,color:#fff
```

---

## LLM Layer

All LLM calls go through `providers/llm_factory.py` which:
1. Resolves the provider (`groq` / `anthropic` / `google`) from the agent's config entry
2. Attaches a module-level `_UsageTracker` callback that accumulates `prompt_tokens` + `completion_tokens` per call
3. Returns a LangChain `BaseChatModel` — all agents use `.with_structured_output(PydanticModel)` so responses are always type-safe

Token usage is printed at the end of every run:

```
── Token Usage ──────────────────────────────────────
  research         in:  380  out: 240  total:  620
  script           in:  540  out: 195  total:  735
  quality_gate     in:  640  out: 110  total:  750
  screenplay       in:  730  out: 680  total: 1410
  image_prompt     in:  620  out: 590  total: 1210
  metadata         in:  480  out: 390  total:  870
  TOTAL            in: 3390  out:2205  total: 5595
─────────────────────────────────────────────────────
```

---

## Performance Profile

Numbers below are for a ~60s Short (5–6 scenes). Long-form videos scale roughly linearly with scene count — image generation dominates, and Pollinations rate-limiting (HTTP 429 backoff) adds variance as concurrency rises.

| Stage | Time (before) | Time (after optimisation) | Notes |
|---|---|---|---|
| LLM calls (×6) | ~6s | ~6s | Not a bottleneck at Groq speeds |
| Image gen (5 imgs) | ~115s | ~40s | ThreadPoolExecutor, 3 workers |
| Voiceover (6 scenes) | ~18s | ~3s | asyncio.gather, all in parallel |
| Video stitch | ~45s | ~45s | CPU-bound moviepy, hard to parallelize |
| **Total** | **~3 min** | **~1.5 min** | |

---

## Tech Stack

| Concern | Library / Service |
|---|---|
| Agent orchestration | LangGraph 0.2+ |
| LLM abstraction | LangChain Core + provider SDKs |
| LLM provider (default) | Groq (llama-3.3-70b-versatile, llama-3.1-8b-instant) |
| Image generation | Pollinations.ai — FLUX (free) or Google Imagen 3 |
| Text-to-speech | edge-tts (Microsoft Azure Neural, free) |
| Video assembly | moviepy 1.x |
| Image processing | Pillow, NumPy |
| FFmpeg | imageio-ffmpeg (bundled, no system install needed) |
| Config | PyYAML + python-dotenv |
| Type safety | Pydantic v2 (structured LLM outputs + state types) |
