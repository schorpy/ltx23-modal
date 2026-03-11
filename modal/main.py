import time
from pathlib import Path

from app import FRAME_RATE, OUTPUTS_PATH, app, outputs
from model import LTX23
from utils import build_generation_kwargs, get_num_frames, resolve_image_input

# Import api so Modal registers the ASGI app when this file is the entrypoint
import api  # noqa: F401


@app.local_entrypoint()
def main(
    prompt="An animated polar bear walks into an igloo and says 'I'm home! Who is ready to party?'",
    num_inference_steps: int = 40,
    guidance_scale: float = 4.0,
    seconds: int = 5,
    width: int = 1536,
    height: int = 1024,
    seed: int = 42,
    use_detailer_lora: bool = False,
    image_path: str = "",
    image_url: str = "",
    image_strength: float = 1.0,
    enhance_prompt: bool = False,
    # retake args (optional)
    retake_video: str = "",
    retake_start: float = 0.0,
    retake_end: float = 0.0,
):
    ltx23 = LTX23()
    start = time.time()

    if retake_video:
        # --- Retake mode ---
        if retake_start >= retake_end:
            raise ValueError("retake_start must be less than retake_end")
        print(f"🎬 Retake '{retake_video}' [{retake_start}s → {retake_end}s]: '{prompt}'")
        call = ltx23.retake.spawn(
            video_mp4_name=retake_video,
            prompt=prompt,
            start_time=retake_start,
            end_time=retake_end,
            seed=seed,
            enhance_prompt=enhance_prompt,
        )
    else:
        # --- Generate mode ---
        num_frames = get_num_frames(seconds)
        print(f"🎥 Generating video from prompt '{prompt}'")
        print(f"🎥 {num_frames} frames for {seconds}s at {FRAME_RATE:.0f} fps")

        image_bytes, image_filename = resolve_image_input(image_path or None, image_url or None)
        call = ltx23.generate.spawn(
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
    print(f"🎥 Job id: {job_id}")

    mp4_name = call.get()
    print(f"🎥 Client received video in {int(time.time() - start)}s")
    print(f"🎥 Saved to Modal Volume: {mp4_name}")

    local_dir = Path("outputs")
    local_dir.mkdir(exist_ok=True, parents=True)
    local_path = local_dir / mp4_name
    local_path.write_bytes(b"".join(outputs.read_file(mp4_name)))
    print(f"🎥 Saved locally: {local_path}")
