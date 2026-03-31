import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    project_root: Path
    video_theme_docx: Path
    output_dir: Path

    dashscope_api_key: str
    qwen_model: str
    qwen_base_url: str
    nano_api_key: str
    nano_base_url: str
    nano_image_model: str
    nano_image_models: list[str]
    nano_image_size: str
    drawing_mode: bool
    image_generate_every_n: int
    sketch_style_prompt: str
    video_width: int
    video_height: int
    video_fps: int
    subtitle_font_path: str
    subtitle_font_size: int
    demo_video_name: str
    voice_enabled: bool
    voice_name: str
    voice_rate: str
    voice_volume: str
    bgm_enabled: bool
    bgm_dir: Path
    bgm_volume: float
    directing_enabled: bool
    directing_temperature: float
    reuse_existing: bool
    force_regen_storyboard: bool
    force_regen_directing: bool
    force_regen_images: bool
    force_regen_voice: bool
    force_regen_video: bool



def load_settings() -> Settings:
    project_root = Path(__file__).resolve().parent.parent

    docx_rel = os.getenv("VIDEO_THEME_DOCX", "data/theme.docx")
    output_rel = os.getenv("OUTPUT_DIR", "outputs")

    nano_image_model = os.getenv("NANO_IMAGE_MODEL", "gemini-2.5-flash-image").strip()
    nano_models_raw = os.getenv("NANO_IMAGE_MODELS", "").strip()
    nano_image_models = [m.strip() for m in nano_models_raw.split(",") if m.strip()]
    if not nano_image_models:
        nano_image_models = [nano_image_model]

    drawing_mode = os.getenv("DRAWING_MODE", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    try:
        image_generate_every_n = max(1, int(os.getenv("IMAGE_GENERATE_EVERY_N", "1")))
    except ValueError:
        image_generate_every_n = 2
    try:
        video_width = max(640, int(os.getenv("VIDEO_WIDTH", "1280")))
    except ValueError:
        video_width = 1280
    try:
        video_height = max(360, int(os.getenv("VIDEO_HEIGHT", "720")))
    except ValueError:
        video_height = 720
    try:
        video_fps = max(12, int(os.getenv("VIDEO_FPS", "24")))
    except ValueError:
        video_fps = 24
    try:
        subtitle_font_size = max(24, int(os.getenv("SUBTITLE_FONT_SIZE", "42")))
    except ValueError:
        subtitle_font_size = 42
    voice_enabled = os.getenv("VOICE_ENABLED", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    bgm_enabled = os.getenv("BGM_ENABLED", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    try:
        bgm_volume = float(os.getenv("BGM_VOLUME", "0.2"))
    except ValueError:
        bgm_volume = 0.2
    directing_enabled = os.getenv("DIRECTING_ENABLED", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    try:
        directing_temperature = float(os.getenv("DIRECTING_TEMPERATURE", "0.6"))
    except ValueError:
        directing_temperature = 0.6
    reuse_existing = os.getenv("REUSE_EXISTING", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    force_regen_storyboard = os.getenv("FORCE_REGEN_STORYBOARD", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    force_regen_directing = os.getenv("FORCE_REGEN_DIRECTING", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    force_regen_images = os.getenv("FORCE_REGEN_IMAGES", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    force_regen_voice = os.getenv("FORCE_REGEN_VOICE", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    force_regen_video = os.getenv("FORCE_REGEN_VIDEO", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

    return Settings(
        project_root=project_root,
        video_theme_docx=(project_root / docx_rel).resolve(),
        output_dir=(project_root / output_rel).resolve(),
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY", "").strip(),
        qwen_model=os.getenv("QWEN_MODEL", "qwen3.5-omni-plus").strip(),
        qwen_base_url=os.getenv(
            "QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ).strip(),
        nano_api_key=os.getenv("NANO_API_KEY", "").strip(),
        nano_base_url=os.getenv("NANO_BASE_URL", "https://new.suxi.ai/v1").strip(),
        nano_image_model=nano_image_model,
        nano_image_models=nano_image_models,
        nano_image_size=os.getenv("NANO_IMAGE_SIZE", "1024x1024").strip(),
        drawing_mode=drawing_mode,
        image_generate_every_n=image_generate_every_n,
        sketch_style_prompt=os.getenv(
            "SKETCH_STYLE_PROMPT",
            (
                "simple hand-drawn doodle style, black clean outlines, soft colored pencil fill, "
                "white paper background, minimal scene details, childlike but warm, consistent character design"
            ),
        ).strip(),
        video_width=video_width,
        video_height=video_height,
        video_fps=video_fps,
        subtitle_font_path=os.getenv(
            "SUBTITLE_FONT_PATH", "C:/Windows/Fonts/msyh.ttc"
        ).strip(),
        subtitle_font_size=subtitle_font_size,
        demo_video_name=os.getenv("DEMO_VIDEO_NAME", "demo.mp4").strip(),
        voice_enabled=voice_enabled,
        voice_name=os.getenv("VOICE_NAME", "zh-CN-XiaoxiaoNeural").strip(),
        voice_rate=os.getenv("VOICE_RATE", "-8%").strip(),
        voice_volume=os.getenv("VOICE_VOLUME", "+0%").strip(),
        bgm_enabled=bgm_enabled,
        bgm_dir=(project_root / os.getenv("BGM_DIR", "data/music")).resolve(),
        bgm_volume=bgm_volume,
        directing_enabled=directing_enabled,
        directing_temperature=directing_temperature,
        reuse_existing=reuse_existing,
        force_regen_storyboard=force_regen_storyboard,
        force_regen_directing=force_regen_directing,
        force_regen_images=force_regen_images,
        force_regen_voice=force_regen_voice,
        force_regen_video=force_regen_video,
    )
