# 视频生成 Agent（LangGraph）

基于 **LangGraph + 多模型 API + MoviePy** 的自动视频生成工作流。

本项目用于将长文档（`.docx`）自动转换为短视频，支持：
- 文本拆解与分镜脚本生成
- 每场景配图（支持模型生成 + 本地兜底）
- 旁白合成（TTS）
- 导演调度（镜头运动策略）
- 字幕分段显示（短句口播风格）
- 背景音乐混音
- 断点续跑与“已存在则跳过”

---

## 1. 适用场景

适合“主题型内容自动视频化”工作：
- 心理科普 / 观点表达 / 教育反思
- 自媒体账号批量出片
- 有人工微调诉求（改局部，不重跑全流程）

---

## 2. 核心架构

工作流由 LangGraph 编排，顺序如下：

1. `load_docx`
2. `load_existing`（读取已有产物）
3. `split_text`
4. `generate_storyboard`
5. `generate_images`
6. `synthesize_voice`
7. `plan_directing`
8. `compose_video`
9. `save_storyboard`

对应实现见：
- `src/graph.py`
- `src/nodes.py`

### 2.1 数据状态（State）

`src/state.py` 中的 `VideoState` 维护运行过程关键字段：
- `raw_text`, `chunks`
- `storyboard`
- `image_paths`, `voice_paths`
- `output_video`, `output_json`
- `warnings`

---

## 3. 节点职责说明

### `load_docx_node`
读取 `data/theme.docx`（或 `.env` 中指定路径）并提取正文。

### `load_existing_artifacts_node`
读取 `outputs/storyboard.json`，将已有结果注入状态（可复用）。

### `split_text_node`
按中文句号/问号/感叹号切分文本，形成模型输入块。

### `generate_storyboard_node`
生成 6 段分镜 JSON（`scene_id/duration_sec/voiceover/subtitle/visual_prompt`）。

### `image_generate_node`
按场景生成图片：
- 优先使用 API 模型（`NANO_IMAGE_MODELS`）
- 失败时自动兜底 `data/pics` 本地图
- 支持“已存在即跳过”

### `synthesize_voice_node`
为每场景 `voiceover` 生成语音，写入 `outputs/voice/scene_xx.mp3`，并计算：
- `voice_duration_sec`
- `final_duration_sec`（场景最终时长）

### `plan_directing_node`
导演调度节点，为每场景给出镜头运动策略：
- `camera_move`：`zoom_in/zoom_out/pan_left/pan_right/pan_up/pan_down/static`
- `motion_strength`

### `compose_video_node`
合成最终视频：
- 图片 + 动态镜头
- 字幕短句分段显示（不是整段长字幕）
- 旁白叠加
- BGM 混音

### `save_storyboard_node`
写入 `outputs/storyboard.json`（便于复用与手工微调）。

---

## 4. 可重入与省 Token 机制

项目默认支持“**有就复用，缺了再生成**”。

通过 `.env` 控制：
- `REUSE_EXISTING=true`
- `FORCE_REGEN_STORYBOARD=false`
- `FORCE_REGEN_DIRECTING=false`
- `FORCE_REGEN_IMAGES=false`
- `FORCE_REGEN_VOICE=false`
- `FORCE_REGEN_VIDEO=false`

### 典型操作

- 只重做视频合成（不重新生成图和语音）：
  - `FORCE_REGEN_VIDEO=true`
- 你手工改了某场图后，只重合成：
  - 保持 `REUSE_EXISTING=true`
  - `FORCE_REGEN_IMAGES=false`
  - `FORCE_REGEN_VIDEO=true`

---

## 5. 目录结构

```text
视频生成Agent/
  data/
    theme.docx
    pics/
      *.png
    music/
      music.mp3
  outputs/
    images/
    voice/
    storyboard.json
    demo.mp4
  src/
    config.py
    state.py
    nodes.py
    graph.py
  run.py
  .env
```

---

## 6. 安装与运行

### 6.1 安装依赖

```bash
pip install -U langgraph langchain-openai python-docx python-dotenv moviepy openai httpx edge-tts pillow numpy
```

### 6.2 运行

```bash
python run.py
```

输出：
- `outputs/demo.mp4`
- `outputs/storyboard.json`

---

## 7. 关键配置（.env）

下面是常用配置项（示例）：

```env
VIDEO_THEME_DOCX=data/theme.docx
OUTPUT_DIR=outputs

# 文本模型（分镜 / 导演）
DASHSCOPE_API_KEY=...
QWEN_MODEL=qwen3.5-omni-plus
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# 生图
NANO_API_KEY=...
NANO_BASE_URL=https://new.suxi.ai/v1
NANO_IMAGE_MODELS=gemini-3.1-flash-image-preview,gemini-2.5-flash-image
NANO_IMAGE_SIZE=1024x1024
DRAWING_MODE=true
IMAGE_GENERATE_EVERY_N=1
SKETCH_STYLE_PROMPT=simple hand-drawn doodle style, black clean outlines...

# 语音
VOICE_ENABLED=true
VOICE_NAME=zh-CN-XiaoxiaoNeural
VOICE_RATE=-8%
VOICE_VOLUME=+0%

# 背景音乐
BGM_ENABLED=true
BGM_DIR=data/music
BGM_VOLUME=0.18

# 导演调度
DIRECTING_ENABLED=true
DIRECTING_TEMPERATURE=0.6

# 复用与强制重跑
REUSE_EXISTING=true
FORCE_REGEN_STORYBOARD=false
FORCE_REGEN_DIRECTING=false
FORCE_REGEN_IMAGES=false
FORCE_REGEN_VOICE=false
FORCE_REGEN_VIDEO=false
```

---

## 8. 字幕逻辑（当前版本）

当前字幕策略为“口播短句分段”，核心目标：
- 一口气可读
- 不长段压屏
- 与场景时长对齐

处理方式：
1. 使用 `voiceover` 作为字幕源（不是摘要 `subtitle`）
2. 按标点优先切分
3. 超长片段按长度再切
4. 每段按文本长度分配显示时长

> 若需要“逐字精确卡点”，建议后续接入 TTS 时间戳/强制对齐（ASR forced alignment）生成 SRT。

---

## 9. 常见问题

### Q1. `model_not_found` 导致无法出图
可能是模型通道不可用。
当前项目会自动：
- 记录 warning
- 使用 `data/pics` 本地图兜底，避免整条流程中断

### Q2. 视频没声音
检查：
- `VOICE_ENABLED=true`
- `edge-tts` 是否安装
- `outputs/voice/*.mp3` 是否生成

### Q3. 字幕和画面仍不匹配
建议先全量重跑一次，避免复用旧产物：
- `FORCE_REGEN_VOICE=true`
- `FORCE_REGEN_VIDEO=true`
- 必要时 `FORCE_REGEN_STORYBOARD=true`

---

## 10. 安全建议

- 一旦密钥泄露，立即在服务端重置
- 仓库应包含：
  - `.gitignore` 中加入 `.env` 与 `env/`
  - 使用示例文件（如 `.env.example`）代替真实密钥

---

## 11. 后续可扩展

- 旁白期间 BGM 自动 ducking
- 逐字级字幕时间戳
- 多镜头模板库（景别/节奏）
- 批量主题队列与自动发布

---

## 12. 快速结论

这是一个“可复用、可插拔、可断点续跑”的视频生产 Agent。  
它已经具备实用生产能力，尤其适合你这种需要“先自动生成，再手工局部精修”的工作流。
