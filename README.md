# LTX-2.3 Video Generation API

FastAPI wrapper around your exact ComfyUI LTX-2.3 workflow — two-stage pipeline with 2x spatial upscale, audio generation, prompt enhancement, and tiled VAE decode.

## Quick Start

```bash
cd comfyui-api
bash run.sh
```

ComfyUI must already be running on `127.0.0.1:8188`.

## API Usage

### Generate a video (minimal)

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "A drone shot flying over a mountain lake at sunrise, cinematic, 4k"}'
```

### Generate with full control

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A close-up of rain falling on city streets at night, neon reflections",
    "width": 1920,
    "height": 1080,
    "num_frames": 480,
    "steps": 50,
    "cfg": 4.0,
    "seed": 42,
    "fps": 24,
    "enhance_prompt": true
  }'
```

### Response

```json
{
  "status": "completed",
  "prompt_id": "abc123...",
  "filename": "video/api_deadbeef_00001_.mp4",
  "download_url": "/download/video/api_deadbeef_00001_.mp4",
  "generation_time_seconds": 120.5
}
```

### Download the video

```bash
curl -O http://localhost:8000/download/video/api_deadbeef_00001_.mp4
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `COMFYUI_HOST` | `127.0.0.1` | ComfyUI host |
| `COMFYUI_PORT` | `8188` | ComfyUI port |
| `COMFYUI_OUTPUT_DIR` | `/root/ComfyUI/output` | ComfyUI output directory |
| `POLL_INTERVAL` | `2.0` | Seconds between status checks |
| `MAX_WAIT_SECONDS` | `1200` | Max wait before timeout (20 min default for long videos) |

## Pipeline Details

Your workflow does the following for each request:

1. **Prompt Enhancement** — `TextGenerateLTX2Prompt` expands your prompt using Gemma (can be disabled with `enhance_prompt: false`)
2. **Base Generation** — Generates at half resolution using `euler_ancestral` sampler, CFG 4.0, 50 steps with LTXVScheduler
3. **2x Spatial Upscale** — `LTXVLatentUpsampler` doubles resolution in latent space
4. **Upscale Refinement** — Second sampling pass at CFG 1.0 with 3 manual sigma steps
5. **Tiled VAE Decode** — Decodes video frames with tiling to manage VRAM
6. **Audio Decode** — Generates synchronized audio via LTXVAudioVAEDecode
7. **Save** — Combines into final video file

## What Gets Patched Per Request

The API dynamically patches these nodes from your request parameters:

- `153:149` — prompt text + enhance toggle
- `153:124` — width/height (output resolution)
- `153:125` — num_frames
- `153:112` — steps
- `153:139` — cfg
- `153:151` — seed
- `153:140/141` — fps
- `153:123` — negative prompt
- `75` — output filename prefix
