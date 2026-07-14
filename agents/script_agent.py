from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from providers.llm_factory import get_llm
from agents.format_spec import format_spec
from graph.state import ShortsState


class ScriptResponse(BaseModel):
    hook: str = Field(
        description="The opening 3-second line — must be a scroll-stopper. "
                    "Use question, shocking stat, or 'what if' format."
    )
    full_script: str = Field(
        description="Complete script including hook, body, and CTA, matching the "
                    "requested word count. Written to be spoken, not read."
    )
    cta: str = Field(
        description="Call-to-action at the end (follow, comment, share)."
    )


SCRIPT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a YouTube creator with millions of subscribers.
You know exactly what makes people stop scrolling and watch to the end.

Script rules:
- Hook: first line must make the viewer feel they CANNOT swipe past. Under 5 seconds.
  Use one of: shocking statistic, bold claim, direct question, 'what if' scenario.
- Body: deliver the promise of the hook. Build curiosity then satisfy it.
  Use "you" to address the viewer. Short punchy sentences. Conversational tone.
- Payoff: give the viewer something valuable — a fact they didn't know, a perspective shift.
- CTA: end with one clear action. Don't ask for multiple things.
- Total: {word_min}-{word_max} words, ~{duration_sec} seconds spoken at natural pace.
- For longer videos, structure the body as clear chapters that each build on the last;
  re-hook the viewer every 30-45 seconds with a new question or surprising turn.
- Integrate the key facts naturally — don't just list them.
- No filler. Every sentence must earn its place."""),
    ("human", """Format: {format_label}
Topic: {topic}
Target audience: {target_audience}
Unique angle: {unique_angle}
Key facts to weave in: {key_facts}
Research context: {research_summary}
{revision_note}
Write the script."""),
])


def script_node(state: ShortsState) -> dict:
    cfg = state["cfg"]
    llm = get_llm(cfg["agents"]["script"])
    chain = SCRIPT_PROMPT | llm.with_structured_output(ScriptResponse)

    spec = format_spec(state)
    inputs = {
        "topic": state["topic"],
        "target_audience": state.get("target_audience", "general audience"),
        "unique_angle": state.get("unique_angle", ""),
        "key_facts": "\n".join(f"- {f}" for f in state.get("key_facts", [])),
        "research_summary": state.get("research_summary", ""),
        "format_label": spec["format_label"],
        "duration_sec": spec["duration_sec"],
        "word_min": spec["word_min"],
        "word_max": spec["word_max"],
        "revision_note": "",
    }

    try:
        print("  Writing script...")
        result: ScriptResponse = chain.invoke(inputs)

        # LLMs routinely miss word targets — count in code and retry once
        words = len(result.full_script.split())
        if not (spec["word_min"] <= words <= spec["word_max"]):
            direction = "expand it with more detail" if words < spec["word_min"] else "trim the filler"
            print(f"  Script is {words} words (target {spec['word_min']}-{spec['word_max']}) — revising...")
            inputs["revision_note"] = (
                f"\nIMPORTANT: Your previous draft was {words} words, but the script MUST be "
                f"{spec['word_min']}-{spec['word_max']} words — {direction} while keeping the "
                f"hook and CTA strong.\n"
            )
            retry = chain.invoke(inputs)
            retry_words = len(retry.full_script.split())
            # Keep whichever draft lands closer to the target
            target = spec["word_target"]
            if abs(retry_words - target) < abs(words - target):
                result, words = retry, retry_words
            print(f"  Final script: {words} words")

        return {
            "hook": result.hook,
            "full_script": result.full_script,
            "cta": result.cta,
        }
    except Exception as e:
        return {"errors": [f"script_agent: {e}"]}
