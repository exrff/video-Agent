from langgraph.graph import END, START, StateGraph

from .config import Settings
from .nodes import (
    compose_video_node,
    generate_storyboard_node,
    image_generate_node,
    load_existing_artifacts_node,
    load_docx_node,
    plan_directing_node,
    save_storyboard_node,
    synthesize_voice_node,
    split_text_node,
)
from .state import VideoState



def build_graph(settings: Settings):
    graph = StateGraph(VideoState)

    graph.add_node("load_docx", lambda s: load_docx_node(s, settings))
    graph.add_node("load_existing", lambda s: load_existing_artifacts_node(s, settings))
    graph.add_node("split_text", lambda s: split_text_node(s, settings))
    graph.add_node("generate_storyboard", lambda s: generate_storyboard_node(s, settings))
    graph.add_node("generate_images", lambda s: image_generate_node(s, settings))
    graph.add_node("synthesize_voice", lambda s: synthesize_voice_node(s, settings))
    graph.add_node("plan_directing", lambda s: plan_directing_node(s, settings))
    graph.add_node("compose_video", lambda s: compose_video_node(s, settings))
    graph.add_node("save_storyboard", lambda s: save_storyboard_node(s, settings))

    graph.add_edge(START, "load_docx")
    graph.add_edge("load_docx", "load_existing")
    graph.add_edge("load_existing", "split_text")
    graph.add_edge("split_text", "generate_storyboard")
    graph.add_edge("generate_storyboard", "generate_images")
    graph.add_edge("generate_images", "synthesize_voice")
    graph.add_edge("synthesize_voice", "plan_directing")
    graph.add_edge("plan_directing", "compose_video")
    graph.add_edge("compose_video", "save_storyboard")
    graph.add_edge("save_storyboard", END)

    return graph.compile()
