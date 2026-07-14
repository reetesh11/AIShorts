# AI Shorts Studio

Generate complete YouTube videos with a multi-agent LangGraph pipeline — two modes:

- **AutoPilot** — type an idea, get a finished video: research, script, visuals, voiceover and captions.
- **Director's Cut** — your screenplay, your soundtrack: provide a free-form screenplay text file and a music/audio file; AI generates the visuals, applies your transitions, and lays your music over the video (optionally speaking your narration lines on top).

Both modes support **Shorts (~60s, vertical 9:16)** and **long-form (up to 5 minutes, landscape 16:9)** with end credits.

**Free by default** — Groq LLMs (free tier) + Pollinations.ai images (no key needed) + edge-tts.

## Quick start (interactive)

```bash
python studio.py
```

The studio walks you through everything: pick a mode, provide the topic (AutoPilot) or screenplay + music files (Director's Cut), choose Short or long-form (with a tentative length in minutes), add end-credit names for long videos, and pick an image style (modern, caricature, 3D cartoon, anime, photorealistic, cinematic, watercolor, cyberpunk — or auto in AutoPilot). A review screen confirms everything before generation starts, and it ends with the final `.mp4` path.

### Director's Cut screenplay format

Free-form text — an LLM parses it. Scene durations and transitions are honored when stated:

```
THE LONE ASTRONAUT

SCENE 1 (5s) - A lone astronaut drifts silently above Earth,
golden sunrise light on the visor. Slow fade in from black.

SCENE 2 (6s) - Hard cut to a close-up of the helmet visor
reflecting thousands of stars.
```

Timing: with music only, scene durations are treated as weights and scaled so the video exactly fits your music track (looped or trimmed with a fade-out as needed). With narration enabled, the spoken lines drive each scene's length and the music sits underneath at `music.bg_volume`.

## What it produces

- AI-researched, SEO-optimised script with viral hook (AutoPilot) — or your screenplay, parsed faithfully (Director's Cut); script length is enforced in code (~150 words per minute of video)
- One AI-generated image per scene (FLUX via Pollinations, or Imagen 3) — portrait 9:16 for Shorts, landscape 16:9 for long-form; a **recurring-character sheet** plus a run-constant seed keeps the protagonist visually consistent across scenes
- **Ken Burns motion** on every scene: `zoom_in`/`zoom_out` from the screenplay are rendered for real, other scenes get a gentle alternating drift — no static frames
- Voiceover with per-line tone prosody (excited, dramatic, calm, etc.), plus background music: your own track or a **free auto-generated ambient bed** matched to the video's mood
- Final MP4 with per-scene transitions, karaoke-style captions (active-word highlighted yellow), and an end-credits card for long-form videos
- YouTube metadata (AutoPilot): 3 title options, full description, hashtags, thumbnail prompt
- Failed scene images are retried, cached across reruns (resume), and fall back to a neighbouring scene's image rather than breaking sync

## Pipelines

```
AutoPilot:      research → script → quality_gate → screenplay → image_prompt
                         → image_gen → voiceover → metadata → stitch → output

Director's Cut: parse_screenplay → image_prompt → image_gen [→ voiceover] → stitch → output
```

Script length, scene count, research depth, and image orientation all scale with the chosen video length (via `agents/format_spec.py`): a Short targets ~150 words and 5–6 scenes; a 5-minute video targets ~750 words and ~25 scenes in 16:9.

| Agent | Role | Default model |
|---|---|---|
| `research` | Topic facts, viral angle, audience (depth scales with length) | Groq llama-3.3-70b |
| `script` | Length-targeted script with hook + CTA (~150 words/min) | Groq llama-3.3-70b |
| `quality_gate` | Scores hook/pacing/CTA against the length target, improves weak hooks | Groq llama-3.1-8b-instant |
| `screenplay` | Scene plans with transitions and timing (~1 scene per 12s) | Groq llama-3.3-70b |
| `image_prompt` | Detailed FLUX/Imagen prompts per scene | Groq llama-3.3-70b |
| `image_gen` | AI image generation (parallel, 3 concurrent) | FLUX / Imagen 3 |
| `voiceover` | Edge TTS with tone-modulated prosody | edge-tts Aria Neural |
| `metadata` | Titles, description, hashtags, thumbnail | Groq llama-3.1-8b-instant |
| `screenplay_parser` | (director) Parses your screenplay into scene plans | Groq llama-3.3-70b |
| `stitch` | Builds a RenderSpec, delegates to the configured renderer | — |
| `output` | Saves `description.md` + `meta.json` | — |

Video assembly is pluggable: renderers live in `renderers/` behind a `VideoRenderer` interface (`config: video.renderer`, default `moviepy`). Adding a backend = one subclass + `@register_renderer("name")`.

## Setup

```bash
git clone https://github.com/reetesh11/AIShorts.git
cd AIShorts

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env — add your GROQ_API_KEY
```

## API Keys

| Key | Required | Free tier | Get it at |
|---|---|---|---|
| `GROQ_API_KEY` | Yes (default config) | 14,400 req/day | [console.groq.com](https://console.groq.com) |
| `GOOGLE_API_KEY` | Only for Imagen 3 images | No | [console.cloud.google.com](https://console.cloud.google.com) |
| `ANTHROPIC_API_KEY` | Only if `provider: anthropic` | No | [console.anthropic.com](https://console.anthropic.com) |

## Usage

```bash
# Interactive studio — mode → inputs → image style → video
python studio.py

# Non-interactive AutoPilot short (original CLI)
python main.py "The speed of light explained simply"

# Dry run — text agents only (no images, no video)
python main.py --dry-run "Quantum computing basics"

# Custom config file
python main.py --config config/config.yaml "Black holes for beginners"

# Save full pipeline state to JSON for inspection
python main.py --output-json state.json "Mars colonization"
```

## Configuration

`config/config.yaml` controls everything:

```yaml
research:
  max_words: 120          # Keep tight for 60s shorts

agents:
  script:
    provider: groq
    model: llama-3.3-70b-versatile
    temperature: 0.7

image_generation:
  provider: pollinations   # Free, no key — or switch to "google" for Imagen 3

image_styles:              # menu shown in studio.py — add a line to add a style
  modern: "sleek modern digital art style, ..."
  caricature: "exaggerated caricature cartoon style, ..."

music:
  bg_volume: 0.25          # music level under narration (director mode)

tts:
  voice: "en-US-AriaNeural"

video:
  renderer: moviepy        # pluggable — see renderers/
  max_long_minutes: 5      # cap for long-form videos
  width: 1080              # shorts 9:16; studio switches to 1920x1080 for long-form
  height: 1920
  fps: 30
  caption_font_size: 58
```

### Switching to Imagen 3 (better image quality)

```yaml
image_generation:
  provider: google
  model: imagen-3.0-generate-002
  aspect_ratio: "9:16"
```

Requires `GOOGLE_API_KEY` with billing enabled.

## Output structure

```
outputs/{project_slug}/
├── short.mp4            # Final video (9:16 Short or 16:9 long-form)
├── description.md       # Script, screenplay, credits, metadata — ready to copy-paste
├── meta.json            # Title, hashtags, thumbnail prompt (compact JSON)
├── credits.png          # End-credits card (only when credits were added)
├── audio/
│   └── scene_01.mp3     # Per-scene TTS audio (when narration is used)
└── images/
    └── scene_01.png     # AI-generated scene image
```

## Requirements

- Python 3.11+
- ffmpeg (bundled automatically via `imageio-ffmpeg`)
- macOS or Linux (Windows untested)
