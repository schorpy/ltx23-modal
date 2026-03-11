import modal

from app import OUTPUTS_PATH, app, image, outputs
from model import LTX23
from utils import build_generation_kwargs, fetch_image_from_url, try_get_call_result


# ---------------------------------------------------------------------------
# FastAPI app builder
# ---------------------------------------------------------------------------


def build_web_app():
    from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
    from fastapi.responses import StreamingResponse
    from modal.exception import NotFoundError

    web_app = FastAPI()

    def get_call_or_404(job_id: str) -> modal.FunctionCall:
        try:
            return modal.FunctionCall.from_id(job_id)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail="Unknown job_id") from exc

    # ------------------------------------------------------------------
    # Generate
    # ------------------------------------------------------------------

    @web_app.post("/generate")
    async def generate_video(
        request: Request,
        prompt: str | None = Form(None),
        num_inference_steps: int = Form(40),
        guidance_scale: float = Form(4.0),
        seconds: int = Form(5),
        width: int = Form(1536),
        height: int = Form(1024),
        seed: int = Form(42),
        use_detailer_lora: bool = Form(False),
        image_strength: float = Form(1.0),
        image_url: str | None = Form(None),
        image_path: UploadFile | None = File(None),
        enhance_prompt: bool = Form(False),
    ):
        if request.headers.get("content-type", "").startswith("application/json"):
            raise HTTPException(status_code=400, detail="Use multipart form data")
        if prompt is None:
            raise HTTPException(status_code=400, detail="Missing prompt")

        image_bytes = None
        image_filename = "image.png"
        if image_path is not None and image_url:
            raise HTTPException(status_code=400, detail="Provide image_path or image_url, not both")
        if image_path is not None:
            image_bytes = await image_path.read()
            image_filename = image_path.filename or image_filename
        elif image_url:
            try:
                image_bytes, image_filename = fetch_image_from_url(image_url)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        call = await LTX23().generate.spawn.aio(
            **build_generation_kwargs(
                prompt=prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seconds=seconds,
                width=width,
                height=height,
                seed=seed,
                use_detailer_lora=use_detailer_lora,
                image_bytes=image_bytes,
                image_filename=image_filename,
                image_strength=image_strength,
                enhance_prompt=enhance_prompt,
            )
        )
        job_id = getattr(call, "object_id", None) or str(call)
        base_url = str(request.base_url).rstrip("/")
        return {
            "job_id": job_id,
            "status_url": f"{base_url}/generate/{job_id}",
            "result_url": f"{base_url}/generate/{job_id}",
        }

    # ------------------------------------------------------------------
    # Retake
    # ------------------------------------------------------------------

    @web_app.post("/retake")
    async def retake_video(
        request: Request,
        video_mp4_name: str = Form(...),
        prompt: str = Form(...),
        start_time: float = Form(...),
        end_time: float = Form(...),
        seed: int = Form(42),
        distilled: bool = Form(True),
        regenerate_audio: bool = Form(True),
        enhance_prompt: bool = Form(False),
    ):
        call = await LTX23().retake.spawn.aio(
            video_mp4_name=video_mp4_name,
            prompt=prompt,
            start_time=start_time,
            end_time=end_time,
            seed=seed,
            distilled=distilled,
            regenerate_audio=regenerate_audio,
            enhance_prompt=enhance_prompt,
        )
        job_id = getattr(call, "object_id", None) or str(call)
        base_url = str(request.base_url).rstrip("/")
        return {
            "job_id": job_id,
            "status_url": f"{base_url}/generate/{job_id}",
            "result_url": f"{base_url}/generate/{job_id}",
        }

    # ------------------------------------------------------------------
    # Poll / fetch result (shared by generate + retake)
    # ------------------------------------------------------------------

    @web_app.head("/generate/{job_id}")
    def status_video(job_id: str):
        call = get_call_or_404(job_id)
        mp4_name = try_get_call_result(call)
        return Response(status_code=200 if mp4_name else 202)

    @web_app.get("/generate/{job_id}")
    def get_video(job_id: str):
        call = get_call_or_404(job_id)
        mp4_name = try_get_call_result(call)
        if mp4_name is None:
            return Response(status_code=202)
        return StreamingResponse(outputs.read_file(mp4_name), media_type="video/mp4")

    return web_app


# ---------------------------------------------------------------------------
# Modal ASGI entrypoint
# ---------------------------------------------------------------------------

_web_app = None


def get_web_app():
    global _web_app
    if _web_app is None:
        _web_app = build_web_app()
    return _web_app


@app.function(image=image, volumes={OUTPUTS_PATH: outputs})
@modal.asgi_app(requires_proxy_auth=True)
def api():
    return get_web_app()
