"""
Director mode pipeline — user supplies the screenplay and the music; the
pipeline supplies the visuals (and optionally TTS narration over the music).

    parse_screenplay → image_prompt → image_gen [→ voiceover] → stitch → output
"""

from langgraph.graph import StateGraph, END
from graph.state import ShortsState
from agents.screenplay_parser_agent import screenplay_parser_node
from agents.image_prompt_agent      import image_prompt_node
from agents.image_gen_agent         import image_gen_node
from agents.voiceover_agent         import voiceover_node
from agents.stitch_agent            import stitch_node
from agents.output_agent            import output_node


def build_director_pipeline(narration: bool = False) -> StateGraph:
    workflow = StateGraph(ShortsState)

    workflow.add_node("parse_screenplay", screenplay_parser_node)
    workflow.add_node("image_prompt",     image_prompt_node)
    workflow.add_node("image_gen",        image_gen_node)
    if narration:
        workflow.add_node("voiceover", voiceover_node)
    workflow.add_node("stitch", stitch_node)
    workflow.add_node("output", output_node)

    # Sequential — same rationale as the movie pipeline (see ARCHITECTURE.md)
    workflow.set_entry_point("parse_screenplay")
    workflow.add_edge("parse_screenplay", "image_prompt")
    workflow.add_edge("image_prompt",     "image_gen")
    if narration:
        workflow.add_edge("image_gen", "voiceover")
        workflow.add_edge("voiceover", "stitch")
    else:
        workflow.add_edge("image_gen", "stitch")
    workflow.add_edge("stitch", "output")
    workflow.add_edge("output", END)

    return workflow.compile()
