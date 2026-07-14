"""
Screenplay Parser Agent (director mode) — parses a free-form screenplay text
file into structured scene plans. It is a faithful translator, not a writer:
it preserves the author's scenes, order, durations, transitions, and any
narration lines rather than inventing content.
"""

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from providers.llm_factory import get_llm
from graph.state import ShortsState


class NarrationLineModel(BaseModel):
    text: str = Field(description="Exact narration/dialogue line from the screenplay")
    tone: str = Field(
        description="TTS delivery tone inferred from the scene's mood: "
                    "excited | mysterious | dramatic | energetic | calm | warm | inspiring | neutral"
    )


class ParsedSceneModel(BaseModel):
    scene_id: int = Field(description="Scene number starting from 1, in screenplay order")
    image_description: str = Field(
        description="Visual description for AI image generation, built from the "
                    "screenplay's scene description: subject, action, composition, "
                    "lighting, mood, setting."
    )
    narration_lines: list[NarrationLineModel] = Field(
        default_factory=list,
        description="Narration/dialogue lines written in the screenplay for this "
                    "scene. Empty list if the scene has no spoken lines. NEVER invent lines.",
    )
    transition_in: str = Field(
        description="How this scene enters, from the screenplay if stated, otherwise "
                    "inferred from mood: dissolve | cut | fade | zoom_in | zoom_out"
    )
    duration_hint: float = Field(
        description="Scene duration in seconds. Use the screenplay's stated duration "
                    "(e.g. '(5s)') when given; otherwise estimate from the scene's weight (3-10)."
    )


class ScreenplayParseResponse(BaseModel):
    title: str = Field(description="Short title for the film, from the screenplay or inferred")
    recurring_character: str = Field(
        default="",
        description="If the screenplay features a recurring subject/character, one precise "
                    "visual description (from the author's descriptions): type, colors, "
                    "distinguishing features. Empty string if none.",
    )
    scene_plans: list[ParsedSceneModel] = Field(description="All scenes in screenplay order")


PARSER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a screenplay parser for an AI video generator.
You convert a human-written screenplay into a precise structured scene list.

Rules:
- PRESERVE the author's intent: do not add, drop, merge, or reorder scenes
- Use stated durations exactly (e.g. "SCENE 2 (8s)" → duration_hint 8); estimate only when missing
- Use stated transitions ("slow fade in", "hard cut") mapped to: dissolve | cut | fade | zoom_in | zoom_out; infer from mood only when unstated
- image_description must be concrete enough for an AI image generator: subject, action, composition, lighting, mood, setting — expand the author's visual notes, never contradict them
- narration_lines: only lines the author wrote to be SPOKEN (dialogue, voiceover, narration). Scene directions and visual descriptions are NOT narration. Empty list if none.
- Music/soundtrack notes in the screenplay are handled elsewhere — do not turn them into scenes or narration"""),
    ("human", """Screenplay:

{screenplay_text}

Parse it into the structured scene list."""),
])


def screenplay_parser_node(state: ShortsState) -> dict:
    cfg = state["cfg"]
    agent_cfg = cfg["agents"].get("screenplay_parser", cfg["agents"]["screenplay"])
    llm = get_llm(agent_cfg)
    chain = PARSER_PROMPT | llm.with_structured_output(ScreenplayParseResponse)

    screenplay_text = state.get("screenplay_text", "").strip()
    if not screenplay_text:
        return {"errors": ["screenplay_parser_agent: screenplay text is empty"]}

    try:
        print("  Parsing screenplay...")
        result: ScreenplayParseResponse = chain.invoke({"screenplay_text": screenplay_text})

        narration_enabled = state.get("narration_enabled", False)
        scene_plans = []
        for s in result.scene_plans:
            lines = s.narration_lines if narration_enabled else []
            scene_plans.append({
                "scene_id": s.scene_id,
                "image_description": s.image_description,
                "voiceover_lines": [{"text": l.text, "tone": l.tone} for l in lines],
                "transition_in": s.transition_in,
                "duration_hint": s.duration_hint,
            })

        total = sum(s["duration_hint"] for s in scene_plans)
        print(f"  Parsed {len(scene_plans)} scenes (~{total:.0f}s): {result.title}")

        update: dict = {
            "scene_plans": scene_plans,
            "recurring_character": result.recurring_character,
        }
        # The user's chosen style is the source of truth; parser never sets one
        art_style = state.get("art_style_override", "")
        if art_style:
            update["art_style"] = art_style
        return update
    except Exception as e:
        return {"errors": [f"screenplay_parser_agent: {e}"]}
