import asyncio
import base64
import json
import re
from pathlib import Path
from typing import Any

try:
    import edge_tts  # type: ignore
except ImportError:
    edge_tts = None
import httpx
import numpy as np
from docx import Document
from langchain_openai import ChatOpenAI
from moviepy import (
    AudioFileClip,
    ColorClip,
    CompositeAudioClip,
    CompositeVideoClip,
    ImageClip,
    afx,
    concatenate_videoclips,
    vfx,
)
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont

from .config import Settings
from .state import VideoState


def _read_docx_text(path: Path) -> str:
    document = Document(path)
    lines = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
    return "\n".join(lines)


def _chunk_text(text: str, max_chars: int = 900) -> list[str]:
    sentences = re.split(r"(?<=[。！？!?])", text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if not sentence.strip():
            continue
        if len(current) + len(sentence) <= max_chars:
            current += sentence
        else:
            if current:
                chunks.append(current.strip())
            current = sentence

    if current.strip():
        chunks.append(current.strip())

    return chunks[:8]


def load_docx_node(state: VideoState, settings: Settings) -> VideoState:
    warnings = list(state.get("warnings", []))
    if not settings.video_theme_docx.exists():
        raise FileNotFoundError(f"Docx not found: {settings.video_theme_docx}")

    raw_text = _read_docx_text(settings.video_theme_docx)
    if not raw_text:
        warnings.append("DOCX is empty after parsing.")

    return {
        **state,
        "docx_path": str(settings.video_theme_docx),
        "raw_text": raw_text,
        "warnings": warnings,
    }


def split_text_node(state: VideoState, _settings: Settings) -> VideoState:
    raw_text = state.get("raw_text", "")
    chunks = _chunk_text(raw_text)
    warnings = list(state.get("warnings", []))

    if not chunks:
        warnings.append("No text chunks generated.")

    return {
        **state,
        "chunks": chunks,
        "warnings": warnings,
    }


def load_existing_artifacts_node(state: VideoState, settings: Settings) -> VideoState:
    warnings = list(state.get("warnings", []))
    if not settings.reuse_existing:
        return state

    cache_path = settings.output_dir / "storyboard.json"
    if not cache_path.exists():
        return state

    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception as exc:
        warnings.append(f"Existing storyboard.json unreadable, ignored: {exc}")
        return {**state, "warnings": warnings}

    cached_docx = str(payload.get("docx_path", "")).strip()
    if cached_docx:
        try:
            if Path(cached_docx).resolve() != settings.video_theme_docx.resolve():
                warnings.append("Existing storyboard.json is from a different DOCX; ignored.")
                return {**state, "warnings": warnings}
        except Exception:
            pass

    merged = dict(state)
    if isinstance(payload.get("storyboard"), list):
        merged["storyboard"] = payload["storyboard"]
    if isinstance(payload.get("image_paths"), list):
        merged["image_paths"] = payload["image_paths"]
    if isinstance(payload.get("voice_paths"), list):
        merged["voice_paths"] = payload["voice_paths"]
    output_video = payload.get("output_video")
    if isinstance(output_video, str) and output_video.strip():
        merged["output_video"] = output_video
    merged["warnings"] = warnings
    return merged


def _fallback_storyboard(chunks: list[str]) -> list[dict[str, Any]]:
    storyboard: list[dict[str, Any]] = []
    for i, chunk in enumerate(chunks[:6], start=1):
        storyboard.append(
            {
                "scene_id": i,
                "duration_sec": 12,
                "voiceover": chunk[:160],
                "subtitle": chunk[:80],
                "visual_prompt": "纪录片风格，家庭与校园环境，克制情绪表达，电影感光影",
            }
        )
    return storyboard


def _extract_json_block(text: str) -> str:
    match = re.search(r"```json\s*(.*?)\s*```", text, re.S)
    if match:
        return match.group(1)
    return text.strip()


def generate_storyboard_node(state: VideoState, settings: Settings) -> VideoState:
    if state.get("storyboard") and not settings.force_regen_storyboard:
        return state

    chunks = state.get("chunks", [])
    warnings = list(state.get("warnings", []))

    if not chunks:
        warnings.append("No chunks available for storyboard generation.")
        return {**state, "storyboard": [], "warnings": warnings}

    if not settings.dashscope_api_key:
        warnings.append("DASHSCOPE_API_KEY missing. Used fallback storyboard.")
        return {**state, "storyboard": _fallback_storyboard(chunks), "warnings": warnings}

    llm = ChatOpenAI(
        api_key=settings.dashscope_api_key,
        base_url=settings.qwen_base_url,
        model=settings.qwen_model,
        temperature=0.4,
    )

    source_text = "\n\n".join(chunks)
    prompt = f"""
你是纪录片短视频导演。请基于以下文本，生成 6 个分镜，输出纯 JSON 数组。

要求：
1) 每个元素字段固定为：scene_id, duration_sec, voiceover, subtitle, visual_prompt
2) duration_sec 取 8-20 的整数
3) voiceover 和 subtitle 使用简体中文
4) visual_prompt 用于图像生成，包含镜头、氛围、构图关键词
5) 不要输出数组外的任何解释

文本：
{source_text}
""".strip()

    response = llm.invoke(prompt)
    raw = response.content if isinstance(response.content, str) else str(response.content)
    raw_json = _extract_json_block(raw)

    try:
        parsed = json.loads(raw_json)
        if not isinstance(parsed, list):
            raise ValueError("Model output is not a JSON list")
    except Exception as exc:
        warnings.append(f"Storyboard parse failed, fallback used: {exc}")
        parsed = _fallback_storyboard(chunks)

    return {
        **state,
        "storyboard": parsed,
        "warnings": warnings,
    }


def _fallback_directing(storyboard: list[dict[str, Any]]) -> list[dict[str, Any]]:
    moves = ["zoom_in", "pan_left", "zoom_out", "pan_right", "pan_up", "pan_down"]
    for i, scene in enumerate(storyboard):
        scene["camera_move"] = moves[i % len(moves)]
        scene["motion_strength"] = 0.06
    return storyboard


def plan_directing_node(state: VideoState, settings: Settings) -> VideoState:
    storyboard = state.get("storyboard", [])
    warnings = list(state.get("warnings", []))
    if not storyboard:
        warnings.append("Storyboard is empty. Skipped directing.")
        return {**state, "warnings": warnings}

    if not settings.force_regen_directing:
        ready = all(
            isinstance(s, dict) and str(s.get("camera_move", "")).strip() and s.get("motion_strength") is not None
            for s in storyboard
        )
        if ready:
            return {**state, "storyboard": storyboard, "warnings": warnings}

    if not settings.directing_enabled or not settings.dashscope_api_key:
        return {**state, "storyboard": _fallback_directing(storyboard), "warnings": warnings}

    llm = ChatOpenAI(
        api_key=settings.dashscope_api_key,
        base_url=settings.qwen_base_url,
        model=settings.qwen_model,
        temperature=settings.directing_temperature,
    )
    compact = [
        {
            "scene_id": s.get("scene_id"),
            "subtitle": s.get("subtitle", ""),
            "voiceover": str(s.get("voiceover", ""))[:120],
        }
        for s in storyboard
    ]
    prompt = (
        "你是短视频导演。请为每个分镜规划镜头运动。"
        "输出纯JSON数组，每个元素只包含scene_id,camera_move,motion_strength。"
        "camera_move只允许: zoom_in,zoom_out,pan_left,pan_right,pan_up,pan_down,static。"
        "motion_strength取0.03-0.12小数。不得输出其他文字。\\n\\n"
        f"分镜输入:\\n{json.dumps(compact, ensure_ascii=False)}"
    )

    try:
        response = llm.invoke(prompt)
        raw = response.content if isinstance(response.content, str) else str(response.content)
        raw_json = _extract_json_block(raw)
        plan = json.loads(raw_json)
        if not isinstance(plan, list):
            raise ValueError("directing output is not list")
        by_id = {int(x["scene_id"]): x for x in plan if isinstance(x, dict) and "scene_id" in x}
        for scene in storyboard:
            sid = int(scene.get("scene_id", 0))
            picked = by_id.get(sid, {})
            move = str(picked.get("camera_move", "static"))
            strength = float(picked.get("motion_strength", 0.06))
            if move not in {"zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down", "static"}:
                move = "static"
            strength = max(0.03, min(strength, 0.12))
            scene["camera_move"] = move
            scene["motion_strength"] = strength
    except Exception as exc:
        warnings.append(f"Directing plan failed, fallback used: {exc}")
        storyboard = _fallback_directing(storyboard)

    return {**state, "storyboard": storyboard, "warnings": warnings}


def _safe_stem(scene_id: int) -> str:
    return f"scene_{scene_id:02d}"


def _download_image(url: str, target_path: Path) -> None:
    with httpx.Client(timeout=60) as client:
        response = client.get(url)
        response.raise_for_status()
        target_path.write_bytes(response.content)


def _extract_first_image_url(text: str) -> str | None:
    markdown_match = re.search(r"!\[[^\]]*\]\((https?://[^)]+)\)", text)
    if markdown_match:
        return markdown_match.group(1)
    plain_match = re.search(r"(https?://\S+\.(?:png|jpg|jpeg|webp))", text, re.I)
    if plain_match:
        return plain_match.group(1)
    return None


def _list_local_fallback_images(settings: Settings) -> list[Path]:
    pics_dir = settings.project_root / "data" / "pics"
    if not pics_dir.exists():
        return []
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = [p for p in pics_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
    files.sort(key=lambda p: p.name)
    return files


def _generate_image_via_chat(client: OpenAI, model_name: str, prompt: str) -> str:
    last_exc: Exception | None = None
    for _ in range(3):
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Generate one image for this prompt and return only markdown image link. "
                            f"Prompt: {prompt}"
                        ),
                    }
                ],
                temperature=0.6,
                timeout=120,
            )
            content = completion.choices[0].message.content or ""
            image_url = _extract_first_image_url(content)
            if image_url:
                return image_url
            last_exc = ValueError("Chat image output did not include an image URL.")
        except Exception as exc:
            last_exc = exc
    if last_exc:
        raise last_exc
    raise ValueError("Chat image generation failed.")


def image_generate_node(state: VideoState, settings: Settings) -> VideoState:
    storyboard = state.get("storyboard", [])
    warnings = list(state.get("warnings", []))

    if not storyboard:
        warnings.append("Storyboard is empty. Skipped image generation.")
        return {**state, "image_paths": [], "warnings": warnings}

    if not settings.nano_api_key:
        warnings.append("NANO_API_KEY missing. Skipped image generation.")
        return {**state, "image_paths": [], "warnings": warnings}

    image_dir = settings.output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI(api_key=settings.nano_api_key, base_url=settings.nano_base_url)
    image_paths: list[str] = []
    candidate_models = settings.nano_image_models or [settings.nano_image_model]
    last_generated_path: str | None = None
    local_fallbacks = _list_local_fallback_images(settings)
    model_unavailable = False

    for idx, scene in enumerate(storyboard, start=1):
        scene_id = int(scene.get("scene_id", idx))
        base_prompt = str(scene.get("visual_prompt", "")).strip()
        if settings.drawing_mode:
            prompt = f"{base_prompt}. Style: {settings.sketch_style_prompt}"
        else:
            prompt = base_prompt

        if (
            not settings.force_regen_images
            and settings.image_generate_every_n > 1
            and idx > 1
            and (idx - 1) % settings.image_generate_every_n != 0
        ):
            if last_generated_path:
                scene["image_path"] = last_generated_path
                scene["image_model"] = "reused_previous_scene"
                image_paths.append(last_generated_path)
                continue

        if not prompt:
            warnings.append(f"Scene {scene_id}: empty visual_prompt, skipped.")
            continue

        if model_unavailable and local_fallbacks:
            fallback_img = local_fallbacks[(idx - 1) % len(local_fallbacks)]
            scene["image_path"] = str(fallback_img)
            scene["image_model"] = "local_fallback_data_pics"
            image_paths.append(str(fallback_img))
            last_generated_path = str(fallback_img)
            continue

        try:
            last_error: Exception | None = None
            result = None
            used_model = ""
            existing_scene_path = str(scene.get("image_path", "")).strip()
            if (
                not settings.force_regen_images
                and existing_scene_path
                and Path(existing_scene_path).exists()
            ):
                scene["image_path"] = existing_scene_path
                scene["image_model"] = str(scene.get("image_model", "existing_scene_path"))
                image_paths.append(existing_scene_path)
                last_generated_path = existing_scene_path
                continue
            cached_path = image_dir / f"{_safe_stem(scene_id)}.png"
            if not settings.force_regen_images and cached_path.exists():
                scene["image_path"] = str(cached_path)
                scene["image_model"] = "cached_local_file"
                image_paths.append(str(cached_path))
                last_generated_path = str(cached_path)
                continue

            for model_name in candidate_models:
                try:
                    result = client.images.generate(
                        model=model_name,
                        prompt=prompt,
                        size=settings.nano_image_size,
                    )
                    used_model = model_name
                    break
                except Exception as exc:
                    try:
                        image_url = _generate_image_via_chat(client, model_name, prompt)
                        used_model = model_name
                        output_path = image_dir / f"{_safe_stem(scene_id)}.png"
                        _download_image(image_url, output_path)
                        scene["image_path"] = str(output_path)
                        scene["image_model"] = used_model
                        scene["image_url"] = image_url
                        image_paths.append(str(output_path))
                        last_generated_path = str(output_path)
                        result = "chat_url_mode"
                        break
                    except Exception:
                        last_error = exc
                        continue

            if result is None:
                if last_error:
                    raise last_error
                raise ValueError("No model available for image generation.")
            if isinstance(result, str) and result == "chat_url_mode":
                continue

            item = result.data[0]
            output_path = image_dir / f"{_safe_stem(scene_id)}.png"

            b64_data = getattr(item, "b64_json", None)
            image_url = getattr(item, "url", None)

            if b64_data:
                output_path.write_bytes(base64.b64decode(b64_data))
            elif image_url:
                _download_image(image_url, output_path)
            else:
                raise ValueError("No image payload returned by provider.")

            scene["image_path"] = str(output_path)
            scene["image_model"] = used_model
            image_paths.append(str(output_path))
            last_generated_path = str(output_path)
        except Exception as exc:
            warnings.append(f"Scene {scene_id}: image generation failed: {exc}")
            if "model_not_found" in str(exc):
                model_unavailable = True
            if local_fallbacks:
                fallback_img = local_fallbacks[(idx - 1) % len(local_fallbacks)]
                scene["image_path"] = str(fallback_img)
                scene["image_model"] = "local_fallback_data_pics"
                image_paths.append(str(fallback_img))
                last_generated_path = str(fallback_img)
                warnings.append(f"Scene {scene_id}: used local fallback image {fallback_img.name}")

    return {
        **state,
        "storyboard": storyboard,
        "image_paths": image_paths,
        "warnings": warnings,
    }


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size=size)
    except Exception:
        return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    chars = list(text.strip())
    if not chars:
        return []
    lines: list[str] = []
    current = ""
    for ch in chars:
        candidate = current + ch
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = ch
    if current:
        lines.append(current)
    return lines


def _build_scene_frame(
    image_path: Path,
    width: int,
    height: int,
) -> np.ndarray:
    bg = Image.new("RGB", (width, height), (248, 246, 239))
    source = Image.open(image_path).convert("RGB")
    fitted = source.resize((width, height), Image.Resampling.LANCZOS)
    bg.paste(fitted, (0, 0))

    return np.array(bg)


def _build_subtitle_image(
    text: str,
    width: int,
    height: int,
    font_path: str,
    font_size: int,
) -> np.ndarray:
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(font_path, font_size)
    max_text_width = int(width * 0.88)
    lines = _wrap_text(draw, text.strip(), font, max_text_width)[:2]
    if not lines:
        return np.array(canvas)

    line_gap = int(font_size * 0.25)
    line_heights = []
    line_widths = []
    for line in lines:
        box = draw.textbbox((0, 0), line, font=font)
        line_heights.append(box[3] - box[1])
        line_widths.append(box[2] - box[0])

    total_h = sum(line_heights) + max(0, len(lines) - 1) * line_gap
    pad_x = 26
    pad_y = 18
    box_w = max(line_widths) + pad_x * 2
    box_h = total_h + pad_y * 2
    x0 = int((width - box_w) / 2)
    y0 = int(height - box_h - 36)
    x1 = x0 + box_w
    y1 = y0 + box_h
    draw.rounded_rectangle((x0, y0, x1, y1), radius=16, fill=(0, 0, 0, 190))

    cursor_y = y0 + pad_y
    for i, line in enumerate(lines):
        tx = int((width - line_widths[i]) / 2)
        draw.text((tx, cursor_y), line, font=font, fill=(255, 255, 255, 255))
        cursor_y += line_heights[i] + line_gap
    return np.array(canvas)


def _subtitle_steps(text: str) -> list[str]:
    clean = re.sub(r"\s+", "", text.strip())
    if not clean:
        return []

    # First pass: punctuation-aware split, keeping punctuation attached.
    parts = [p.strip() for p in re.findall(r"[^，。！？；,.!?;]+[，。！？；,.!?;]?", clean) if p.strip()]
    if not parts:
        parts = [clean]

    # Second pass: break overly long chunks so each subtitle line is short enough to read comfortably.
    max_len = 14
    min_len = 4
    chunks: list[str] = []
    for part in parts:
        if len(part) <= max_len:
            chunks.append(part)
            continue

        current = ""
        for ch in part:
            current += ch
            if len(current) >= max_len:
                chunks.append(current)
                current = ""
        if current:
            chunks.append(current)

    # Merge very short tail chunks into previous one to avoid jittery flashes.
    merged: list[str] = []
    for c in chunks:
        if merged and len(c) < min_len:
            merged[-1] += c
        else:
            merged.append(c)
    return merged


def _build_subtitle_clips(
    subtitle_text: str,
    duration: float,
    width: int,
    height: int,
    font_path: str,
    font_size: int,
) -> list[ImageClip]:
    pieces = _subtitle_steps(subtitle_text)
    if not pieces:
        return []

    # Allocate time by piece length to better match speech rhythm.
    total_chars = sum(max(1, len(p)) for p in pieces)
    min_seg = 0.8
    weights = [max(1, len(p)) / total_chars for p in pieces]

    clips: list[ImageClip] = []
    current = 0.0
    for i, piece in enumerate(pieces):
        img = _build_subtitle_image(piece, width, height, font_path, font_size)
        proposed = max(min_seg, duration * weights[i])
        end = duration if i == len(pieces) - 1 else min(duration, current + proposed)
        start = current
        sub_clip = ImageClip(img).with_start(start).with_duration(max(0.05, end - start))
        clips.append(sub_clip)
        current = end
    return clips


def _apply_camera_motion(clip: ImageClip, move: str, strength: float, duration: float, width: int, height: int):
    strength = max(0.03, min(strength, 0.12))
    if move == "zoom_in":
        return clip.with_effects([vfx.Resize(lambda t: 1 + strength * (t / max(duration, 0.1)))])
    if move == "zoom_out":
        return clip.with_effects([vfx.Resize(lambda t: 1 + strength - strength * (t / max(duration, 0.1)))])

    scale = 1.0 + strength
    moved = clip.with_effects([vfx.Resize(scale)])
    max_dx = max(1, int(width * strength * 0.7))
    max_dy = max(1, int(height * strength * 0.7))

    if move == "pan_left":
        return moved.with_position(lambda t: (-int(max_dx * (t / max(duration, 0.1))), 0))
    if move == "pan_right":
        return moved.with_position(lambda t: (int(max_dx * (t / max(duration, 0.1))) - max_dx, 0))
    if move == "pan_up":
        return moved.with_position(lambda t: (0, -int(max_dy * (t / max(duration, 0.1)))))
    if move == "pan_down":
        return moved.with_position(lambda t: (0, int(max_dy * (t / max(duration, 0.1))) - max_dy))
    return clip


async def _synthesize_edge_tts(text: str, out_path: Path, voice_name: str, rate: str, volume: str) -> None:
    if edge_tts is None:
        raise RuntimeError("edge-tts is not installed")
    communicator = edge_tts.Communicate(text, voice=voice_name, rate=rate, volume=volume)
    await communicator.save(str(out_path))


def _pick_bgm_file(music_dir: Path) -> Path | None:
    if not music_dir.exists():
        return None
    exts = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
    files = [p for p in music_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
    if not files:
        return None
    files.sort(key=lambda p: p.name)
    return files[0]


def synthesize_voice_node(state: VideoState, settings: Settings) -> VideoState:
    storyboard = state.get("storyboard", [])
    warnings = list(state.get("warnings", []))
    if not storyboard:
        warnings.append("Storyboard is empty. Skipped voice synthesis.")
        return {**state, "warnings": warnings}

    if not settings.voice_enabled:
        for scene in storyboard:
            fallback_duration = float(scene.get("duration_sec", 12))
            scene["final_duration_sec"] = max(2.0, min(fallback_duration, 30.0))
        return {**state, "storyboard": storyboard, "voice_paths": [], "warnings": warnings}
    if edge_tts is None:
        warnings.append("edge-tts missing. Voice synthesis skipped; using fallback scene durations.")
        for scene in storyboard:
            fallback_duration = float(scene.get("duration_sec", 12))
            scene["final_duration_sec"] = max(2.0, min(fallback_duration, 30.0))
        return {**state, "storyboard": storyboard, "voice_paths": [], "warnings": warnings}

    voice_dir = settings.output_dir / "voice"
    voice_dir.mkdir(parents=True, exist_ok=True)
    voice_paths: list[str] = []

    for idx, scene in enumerate(storyboard, start=1):
        voice_text = str(scene.get("voiceover", "")).strip()
        fallback_duration = float(scene.get("duration_sec", 12))
        fallback_duration = max(2.0, min(fallback_duration, 30.0))

        if not voice_text:
            scene["final_duration_sec"] = fallback_duration
            warnings.append(f"Scene {idx}: empty voiceover, used fallback duration.")
            continue

        existing_voice_path = str(scene.get("voice_path", "")).strip()
        if (
            not settings.force_regen_voice
            and existing_voice_path
            and Path(existing_voice_path).exists()
        ):
            voice_path = Path(existing_voice_path)
        else:
            voice_path = voice_dir / f"scene_{idx:02d}.mp3"
        if settings.force_regen_voice and voice_path.exists():
            try:
                voice_path.unlink()
            except Exception:
                pass
        if not voice_path.exists():
            try:
                asyncio.run(
                    _synthesize_edge_tts(
                        voice_text,
                        voice_path,
                        settings.voice_name,
                        settings.voice_rate,
                        settings.voice_volume,
                    )
                )
            except Exception as exc:
                warnings.append(f"Scene {idx}: voice synth failed: {exc}")

        if not voice_path.exists():
            scene["final_duration_sec"] = fallback_duration
            continue

        try:
            voice_clip = AudioFileClip(str(voice_path))
            raw_duration = float(voice_clip.duration)
            voice_clip.close()
            final_duration = max(2.0, min(raw_duration + 0.15, 30.0))
            scene["voice_path"] = str(voice_path)
            scene["voice_duration_sec"] = round(raw_duration, 3)
            scene["final_duration_sec"] = round(final_duration, 3)
            voice_paths.append(str(voice_path))
        except Exception as exc:
            warnings.append(f"Scene {idx}: voice duration read failed: {exc}")
            scene["final_duration_sec"] = fallback_duration

    return {
        **state,
        "storyboard": storyboard,
        "voice_paths": voice_paths,
        "warnings": warnings,
    }


def compose_video_node(state: VideoState, settings: Settings) -> VideoState:
    storyboard = state.get("storyboard", [])
    warnings = list(state.get("warnings", []))
    if not storyboard:
        warnings.append("Storyboard is empty. Skipped video composition.")
        return {**state, "warnings": warnings}
    out_path = settings.output_dir / settings.demo_video_name
    existing_output = str(state.get("output_video", "")).strip()
    if not settings.force_regen_video:
        if existing_output and Path(existing_output).exists():
            return {**state, "output_video": existing_output, "warnings": warnings}
        if out_path.exists():
            return {**state, "output_video": str(out_path), "warnings": warnings}

    clips = []
    audio_layers = []
    opened_audio_files = []
    current_start = 0.0

    for idx, scene in enumerate(storyboard, start=1):
        image_path = scene.get("image_path")
        if not image_path or not Path(image_path).exists():
            warnings.append(f"Scene {idx}: image missing, skipped in video.")
            continue

        subtitle_text = str(scene.get("voiceover", "")).strip() or str(scene.get("subtitle", "")).strip()
        duration = float(scene.get("final_duration_sec", scene.get("duration_sec", 12)))
        duration = max(2.0, min(duration, 30.0))
        move = str(scene.get("camera_move", "static"))
        motion_strength = float(scene.get("motion_strength", 0.06))

        subtitle_duration = float(scene.get("voice_duration_sec", duration))
        subtitle_duration = max(0.8, min(subtitle_duration, duration))

        frame = _build_scene_frame(
            Path(image_path),
            settings.video_width,
            settings.video_height,
        )
        base_clip = ImageClip(frame).with_duration(duration)
        motion_clip = _apply_camera_motion(
            base_clip,
            move=move,
            strength=motion_strength,
            duration=duration,
            width=settings.video_width,
            height=settings.video_height,
        )
        layers = [
            ColorClip((settings.video_width, settings.video_height), color=(248, 246, 239)).with_duration(duration),
            motion_clip,
        ]
        layers.extend(
            _build_subtitle_clips(
                subtitle_text,
                subtitle_duration,
                settings.video_width,
                settings.video_height,
                settings.subtitle_font_path,
                settings.subtitle_font_size,
            )
        )
        scene_clip = CompositeVideoClip(layers).with_duration(duration)
        clips.append(scene_clip)

        if settings.voice_enabled:
            voice_path = scene.get("voice_path")
            if voice_path and Path(voice_path).exists():
                try:
                    voice_clip = AudioFileClip(str(voice_path))
                    if voice_clip.duration > duration:
                        voice_clip = voice_clip.with_duration(duration)
                    voice_clip = voice_clip.with_start(current_start)
                    opened_audio_files.append(voice_clip)
                    audio_layers.append(voice_clip)
                except Exception as exc:
                    warnings.append(f"Scene {idx}: voice load failed: {exc}")

        current_start += duration

    if not clips:
        warnings.append("No scene clips created. Skipped video composition.")
        return {**state, "warnings": warnings}

    final_clip = concatenate_videoclips(clips, method="compose")

    if settings.bgm_enabled:
        bgm_file = _pick_bgm_file(settings.bgm_dir)
        if bgm_file:
            try:
                bgm = AudioFileClip(str(bgm_file)).with_effects(
                    [
                        afx.AudioLoop(duration=final_clip.duration),
                        afx.MultiplyVolume(settings.bgm_volume),
                    ]
                )
                opened_audio_files.append(bgm)
                audio_layers.append(bgm)
            except Exception as exc:
                warnings.append(f"BGM attach failed: {exc}")
        else:
            warnings.append(f"No BGM file found in {settings.bgm_dir}")

    if audio_layers:
        mixed = CompositeAudioClip(audio_layers)
        final_clip = final_clip.with_audio(mixed)

    settings.output_dir.mkdir(parents=True, exist_ok=True)
    final_clip.write_videofile(
        str(out_path),
        fps=settings.video_fps,
        codec="libx264",
        preset="ultrafast",
        threads=4,
        audio=bool(final_clip.audio),
        audio_codec="aac" if final_clip.audio else None,
        logger=None,
    )

    final_clip.close()
    for clip in clips:
        clip.close()
    for clip in opened_audio_files:
        try:
            clip.close()
        except Exception:
            pass

    return {
        **state,
        "output_video": str(out_path),
        "warnings": warnings,
    }


def save_storyboard_node(state: VideoState, settings: Settings) -> VideoState:
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = settings.output_dir / "storyboard.json"

    payload = {
        "docx_path": state.get("docx_path", ""),
        "scene_count": len(state.get("storyboard", [])),
        "storyboard": state.get("storyboard", []),
        "image_paths": state.get("image_paths", []),
        "voice_paths": state.get("voice_paths", []),
        "output_video": state.get("output_video", ""),
        "warnings": state.get("warnings", []),
    }

    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        **state,
        "output_json": str(output_path),
    }
