from typing import Any

from typing_extensions import TypedDict


class VideoState(TypedDict, total=False):
    docx_path: str
    raw_text: str
    chunks: list[str]
    storyboard: list[dict[str, Any]]
    image_paths: list[str]
    voice_paths: list[str]
    output_video: str
    output_json: str
    warnings: list[str]
