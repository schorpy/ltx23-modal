import os
import string
import time
from pathlib import Path

from app import FRAME_RATE


# ---------------------------------------------------------------------------
# HF token
# ---------------------------------------------------------------------------


def get_hf_token() -> str | None:
    token = os.getenv("HF_TOKEN")
    if token:
        return token
    env_path = Path(".env")
    if not env_path.exists():
        return None
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == "HF_TOKEN":
            return value.strip().strip('"').strip("'")
    return None


# ---------------------------------------------------------------------------
# Video / frame helpers
# ---------------------------------------------------------------------------


def slugify(prompt: str) -> str:
    for char in string.punctuation:
        prompt = prompt.replace(char, "")
    prompt = prompt.replace(" ", "_")[:230]
    return str(int(time.time())) + "_" + prompt + ".mp4"


def get_num_frames(seconds: int) -> int:
    raw = max(int(seconds * FRAME_RATE) + 1, 9)
    k = (raw - 1 + 7) // 8
    return k * 8 + 1


# ---------------------------------------------------------------------------
# Image input resolution
# ---------------------------------------------------------------------------


def fetch_image_from_url(image_url: str) -> tuple[bytes, str]:
    from urllib.parse import urlparse
    from urllib.request import urlopen

    try:
        with urlopen(image_url, timeout=20) as response:
            image_bytes = response.read()
    except Exception as exc:
        raise ValueError("Failed to fetch image_url") from exc
    parsed = urlparse(image_url)
    filename = Path(parsed.path).name or "image.png"
    return image_bytes, filename


def read_local_image(image_path: str) -> tuple[bytes, str]:
    path = Path(image_path)
    return path.read_bytes(), path.name


def resolve_image_input(
    image_path: str | None, image_url: str | None
) -> tuple[bytes | None, str]:
    if image_path and image_url:
        raise ValueError("Provide image_path or image_url, not both")
    if image_path:
        return read_local_image(image_path)
    if image_url:
        return fetch_image_from_url(image_url)
    return None, "image.png"


# ---------------------------------------------------------------------------
# Generation kwargs builder
# ---------------------------------------------------------------------------


def build_generation_kwargs(
    *,
    prompt: str,
    num_inference_steps: int,
    guidance_scale: float,
    seconds: int,
    width: int,
    height: int,
    seed: int,
    use_detailer_lora: bool,
    image_bytes: bytes | None,
    image_filename: str,
    image_strength: float,
    enhance_prompt: bool,
) -> dict:
    return dict(
        prompt=prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        num_frames=get_num_frames(seconds),
        width=width,
        height=height,
        frame_rate=FRAME_RATE,
        seed=seed,
        use_detailer_lora=use_detailer_lora,
        image_bytes=image_bytes,
        image_filename=image_filename,
        image_strength=image_strength,
        enhance_prompt=enhance_prompt,
    )


# ---------------------------------------------------------------------------
# Modal call helpers
# ---------------------------------------------------------------------------


def try_get_call_result(call) -> str | None:
    import modal
    from modal.exception import TimeoutError as ModalTimeoutError

    try:
        return call.get(timeout=0)
    except (ModalTimeoutError, TimeoutError):
        return None
