import json
import uuid
import time
import os
import asyncio
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File, Form
from fastapi.responses import FileResponse
from pydantic import BaseModel
from contextlib import asynccontextmanager
import httpx

COMFYUI_HOST = os.getenv("COMFYUI_HOST", "127.0.0.1")
COMFYUI_PORT = os.getenv("COMFYUI_PORT", "8188")
COMFYUI_BASE = f"http://{COMFYUI_HOST}:{COMFYUI_PORT}"
COMFYUI_OUTPUT_DIR = os.getenv("COMFYUI_OUTPUT_DIR", "/root/ComfyUI/output")
POLL_INTERVAL = float(os.getenv("POLL_INTERVAL", "2.0"))
MAX_WAIT_SECONDS = int(os.getenv("MAX_WAIT_SECONDS", "1200"))

WORKFLOW_T2V_PATH = Path(__file__).parent / "workflow_api.json"
WORKFLOW_I2V_PATH = Path(__file__).parent / "workflow_i2v_api.json"

with open(WORKFLOW_T2V_PATH, "r") as f:
    BASE_WORKFLOW_T2V = json.load(f)

with open(WORKFLOW_I2V_PATH, "r") as f:
    BASE_WORKFLOW_I2V = json.load(f)

jobs: dict[str, dict] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{COMFYUI_BASE}/system_stats", timeout=5)
            resp.raise_for_status()
            print(f"ComfyUI reachable at {COMFYUI_BASE}")
    except Exception as e:
        print(f"WARNING: ComfyUI not reachable at {COMFYUI_BASE}: {e}")
    yield


app = FastAPI(
    title="LTX-2.3 Video Generation API",
    description="Async REST API for LTX-2.3 text-to-video and image-to-video generation via ComfyUI",
    version="3.0.0",
    lifespan=lifespan,
)


class JobResponse(BaseModel):
    job_id: str
    status: str
    mode: str


class StatusResponse(BaseModel):
    job_id: str
    status: str
    mode: Optional[str] = None
    filename: Optional[str] = None
    download_url: Optional[str] = None
    generation_time_seconds: Optional[float] = None
    error: Optional[str] = None


async def upload_image_to_comfyui(image_bytes: bytes, filename: str) -> str:
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{COMFYUI_BASE}/upload/image",
            files={"image": (filename, image_bytes, "image/jpeg")},
            data={"type": "input"},
            timeout=30,
        )
        if resp.status_code != 200:
            raise Exception(f"Failed to upload image to ComfyUI: {resp.text}")
        return resp.json()["name"]


def build_t2v_workflow(
    prompt: str,
    width: int,
    height: int,
    num_frames: int,
    steps: int,
    cfg: float,
    seed: int,
    fps: int,
    negative_prompt: str,
    enhance_prompt: bool,
    job_id: str,
) -> dict:
    wf = json.loads(json.dumps(BASE_WORKFLOW_T2V))

    wf["153:124"]["inputs"]["width"] = width
    wf["153:124"]["inputs"]["height"] = height
    wf["153:125"]["inputs"]["value"] = num_frames
    wf["153:149"]["inputs"]["prompt"] = prompt
    wf["153:149"]["inputs"]["sampling_mode"] = "on" if enhance_prompt else "off"
    wf["153:123"]["inputs"]["text"] = negative_prompt
    wf["153:112"]["inputs"]["steps"] = steps
    wf["153:139"]["inputs"]["cfg"] = cfg
    wf["153:140"]["inputs"]["value"] = float(fps)
    wf["153:141"]["inputs"]["value"] = fps
    wf["153:151"]["inputs"]["noise_seed"] = seed
    wf["75"]["inputs"]["filename_prefix"] = f"video/{job_id}"

    return wf


def build_i2v_workflow(
    prompt: str,
    width: int,
    height: int,
    num_frames: int,
    seed: int,
    fps: int,
    negative_prompt: str,
    image_name: str,
    job_id: str,
) -> dict:
    wf = json.loads(json.dumps(BASE_WORKFLOW_I2V))

    wf["2004"]["inputs"]["image"] = image_name
    wf["2483"]["inputs"]["text"] = prompt
    wf["2612"]["inputs"]["text"] = negative_prompt
    wf["4988"]["inputs"]["value"] = num_frames
    wf["4989"]["inputs"]["value"] = float(fps)
    wf["3059"]["inputs"]["width"] = width // 2
    wf["3059"]["inputs"]["height"] = height // 2
    wf["4832"]["inputs"]["noise_seed"] = seed
    wf["4967"]["inputs"]["noise_seed"] = seed + 1
    wf["4987"]["inputs"]["value"] = False
    wf["4852"]["inputs"]["filename_prefix"] = f"video/{job_id}"

    return wf


async def run_generation(job_id: str, workflow: dict):
    jobs[job_id]["status"] = "processing"
    start_time = time.time()

    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{COMFYUI_BASE}/prompt",
                json={"prompt": workflow, "client_id": job_id},
                timeout=30,
            )
            if resp.status_code != 200:
                raise Exception(f"ComfyUI rejected prompt: {resp.text}")
            data = resp.json()
            if "node_errors" in data and data["node_errors"]:
                raise Exception(f"ComfyUI node errors: {data['node_errors']}")
            prompt_id = data["prompt_id"]

        elapsed = 0
        while elapsed < MAX_WAIT_SECONDS:
            await asyncio.sleep(POLL_INTERVAL)
            elapsed += POLL_INTERVAL
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{COMFYUI_BASE}/history/{prompt_id}", timeout=10)
                if resp.status_code == 200:
                    history = resp.json()
                    if prompt_id in history:
                        result = history[prompt_id]
                        status_info = result.get("status", {})
                        if status_info.get("status_str") == "error":
                            raise Exception(f"ComfyUI error: {status_info.get('messages', [])}")
                        if status_info.get("completed"):
                            filename = find_output_file(result, job_id)
                            jobs[job_id].update({
                                "status": "completed",
                                "filename": filename,
                                "download_url": f"/download/{job_id}",
                                "generation_time_seconds": round(time.time() - start_time, 2),
                            })
                            return

        raise Exception(f"Timed out after {MAX_WAIT_SECONDS}s")

    except Exception as e:
        jobs[job_id].update({
            "status": "failed",
            "error": str(e),
            "generation_time_seconds": round(time.time() - start_time, 2),
        })


def find_output_file(history: dict, job_id: str) -> str:
    outputs = history.get("outputs", {})
    for node_id, node_output in outputs.items():
        for key in ("videos", "images", "gifs"):
            if key in node_output:
                for item in node_output[key]:
                    filename = item.get("filename", "")
                    subfolder = item.get("subfolder", "")
                    if filename:
                        if subfolder:
                            return f"{subfolder}/{filename}"
                        return filename

    output_dir = Path(COMFYUI_OUTPUT_DIR) / "video"
    if output_dir.exists():
        candidates = sorted(
            output_dir.glob(f"{job_id}*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        if candidates:
            return f"video/{candidates[0].name}"

    raise Exception(f"No output file found for job {job_id}")


@app.post("/generate", response_model=JobResponse)
async def generate_video(
    background_tasks: BackgroundTasks,
    prompt: str = Form(...),
    width: int = Form(...),
    height: int = Form(...),
    num_frames: int = Form(default=144),
    steps: int = Form(default=50),
    cfg: float = Form(default=4.0),
    seed: int = Form(default=-1),
    fps: int = Form(default=24),
    negative_prompt: str = Form(default="blurry, low quality, still frame, frames, watermark, overlay, titles, has blurbox, has subtitles"),
    enhance_prompt: bool = Form(default=True),
    image: Optional[UploadFile] = File(default=None),
):
    job_id = uuid.uuid4().hex[:12]
    actual_seed = seed if seed >= 0 else int.from_bytes(os.urandom(4), "big")

    if image is not None:
        image_bytes = await image.read()
        safe_filename = f"{job_id}_{image.filename}"
        image_name = await upload_image_to_comfyui(image_bytes, safe_filename)

        workflow = build_i2v_workflow(
            prompt=prompt,
            width=width,
            height=height,
            num_frames=num_frames,
            seed=actual_seed,
            fps=fps,
            negative_prompt=negative_prompt,
            image_name=image_name,
            job_id=job_id,
        )
        mode = "i2v"
    else:
        image_name = None
        workflow = build_t2v_workflow(
            prompt=prompt,
            width=width,
            height=height,
            num_frames=num_frames,
            steps=steps,
            cfg=cfg,
            seed=actual_seed,
            fps=fps,
            negative_prompt=negative_prompt,
            enhance_prompt=enhance_prompt,
            job_id=job_id,
        )
        mode = "t2v"

    jobs[job_id] = {
        "status": "queued",
        "mode": mode,
        "filename": None,
        "image_name": image_name,
        "download_url": None,
        "generation_time_seconds": None,
        "error": None,
    }

    background_tasks.add_task(run_generation, job_id, workflow)

    return JobResponse(job_id=job_id, status="queued", mode=mode)


@app.get("/status/{job_id}", response_model=StatusResponse)
async def get_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[job_id]
    return StatusResponse(job_id=job_id, **job)


@app.get("/download/{job_id}")
async def download_video(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]

    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail=f"Job is not completed, current status: {job['status']}")

    filename = job.get("filename")
    if not filename:
        raise HTTPException(status_code=404, detail="No file associated with this job")

    file_path = (Path(COMFYUI_OUTPUT_DIR) / filename).resolve()

    if not file_path.is_relative_to(Path(COMFYUI_OUTPUT_DIR).resolve()):
        raise HTTPException(status_code=403, detail="Access denied")
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found on disk")

    media_type = "video/mp4"
    if file_path.suffix == ".webm":
        media_type = "video/webm"

    return FileResponse(path=str(file_path), filename=file_path.name, media_type=media_type)


@app.delete("/delete/{job_id}")
async def delete_video(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]

    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail=f"Job is not completed, current status: {job['status']}")

    filename = job.get("filename")
    if filename:
        file_path = Path(COMFYUI_OUTPUT_DIR) / filename
        if file_path.exists():
            file_path.unlink()

    image_name = job.get("image_name")
    if image_name:
        image_path = Path(COMFYUI_OUTPUT_DIR).parent / "input" / image_name
        if image_path.exists():
            image_path.unlink()

    del jobs[job_id]

    return {"status": "deleted", "job_id": job_id}


@app.get("/health")
async def health():
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{COMFYUI_BASE}/system_stats", timeout=5)
            stats = resp.json() if resp.status_code == 200 else {}
            comfyui_status = "reachable" if resp.status_code == 200 else "error"
    except Exception as e:
        stats = {}
        comfyui_status = "unreachable"

    return {
        "status": "ok",
        "comfyui": comfyui_status,
        "comfyui_url": COMFYUI_BASE,
        "active_jobs": len([j for j in jobs.values() if j["status"] in ("queued", "processing")]),
        "system_stats": stats,
    }


@app.get("/queue")
async def queue_status():
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"{COMFYUI_BASE}/queue", timeout=10)
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail="Failed to get queue status")
        return resp.json()


@app.post("/cancel/{job_id}")
async def cancel_generation(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{COMFYUI_BASE}/queue",
            json={"delete": [job_id]},
            timeout=10,
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail="Failed to cancel in ComfyUI")

    jobs[job_id]["status"] = "cancelled"
    return {"status": "cancelled", "job_id": job_id}
