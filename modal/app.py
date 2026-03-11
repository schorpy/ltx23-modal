import modal
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_ID = "Lightricks/LTX-2.3"
DETAILER_REPO_ID = "Lightricks/LTX-2-19b-IC-LoRA-Detailer"
GEMMA_REPO_ID = "google/gemma-3-12b-it-qat-q4_0-unquantized"
APP_NAME = "ltx23-text-image-to-video"

CHECKPOINT_FILENAME = "ltx-2.3-22b-distilled.safetensors"
DETAILER_LORA_FILENAME = "ltx-2-19b-ic-lora-detailer.safetensors"
SPATIAL_UPSAMPLER_FILENAME = "ltx-2.3-spatial-upscaler-x2-1.0.safetensors"

MINUTES = 60  # seconds
FRAME_RATE = 24.0

# ---------------------------------------------------------------------------
# Image patches (build-time)
# ---------------------------------------------------------------------------


def _patch_fuse_loras():
    """Moved to runtime — applied in LTX23.load_model() instead."""
    print("fuse_loras.py: build-time patch skipped (applied at runtime)")


def _patch_vae_inference_tensor():
    """
    Fix "Inference tensors cannot be saved for backward" in VAE tiled decode.
    """
    import pathlib

    p = pathlib.Path(
        "/root/LTX-2/packages/ltx-core/src/ltx_core/model/video_vae/video_vae.py"
    )
    src = p.read_text()
    changed = False

    old1 = "decoded_tile = self.forward(latent[tile.in_coords], timestep, generator)"
    new1 = "decoded_tile = self.forward(latent[tile.in_coords].clone(), timestep, generator)"
    if old1 in src:
        src = src.replace(old1, new1)
        changed = True
        print("video_vae.py: patched latent slice clone")
    else:
        print("video_vae.py: latent slice patch not needed (already patched or changed)")

    old2 = "sample = self.conv_in(sample, causal=self.causal)"
    new2 = "sample = self.conv_in(sample.clone(), causal=self.causal)"
    if old2 in src:
        src = src.replace(old2, new2)
        changed = True
        print("video_vae.py: patched conv_in sample clone")
    else:
        print("video_vae.py: conv_in patch not needed (already patched or changed)")

    if changed:
        p.write_text(src)
        print("video_vae.py: all patches written successfully")


# ---------------------------------------------------------------------------
# Modal image
# ---------------------------------------------------------------------------

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(
        "git clone https://github.com/Lightricks/LTX-2.git /root/LTX-2",
        "cd /root/LTX-2 && git checkout 9e8a28e17ac4dd9e49695223d50753a1ebda36fe",
        "cd /root/LTX-2 && git rev-parse HEAD",
    )
    .run_function(_patch_fuse_loras)
    .run_function(_patch_vae_inference_tensor)
    .uv_pip_install(
        "accelerate==1.6.0",
        "av==12.0.0",
        "einops==0.8.0",
        "huggingface-hub==0.36.0",
        "numpy==2.0.2",
        "pillow==11.1.0",
        "safetensors==0.5.2",
        "scipy==1.15.1",
        "sentencepiece==0.2.0",
        "torch==2.7.0",
        "torchaudio==2.7.0",
        "tqdm==4.67.1",
        "transformers>=4.52",
        "fastapi[standard]",
        "file:///root/LTX-2/packages/ltx-core",
        "file:///root/LTX-2/packages/ltx-pipelines",
    )
    .env({
        "HF_XET_HIGH_PERFORMANCE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)

# ---------------------------------------------------------------------------
# Modal app, volumes, paths
# ---------------------------------------------------------------------------

app = modal.App(APP_NAME, secrets=[modal.Secret.from_name("HF_TOKEN")])

VOLUME_NAME = "ltx23-outputs"
outputs = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
OUTPUTS_PATH = Path("/outputs")

MODEL_VOLUME_NAME = "ltx23-model"
model_vol = modal.Volume.from_name(MODEL_VOLUME_NAME, create_if_missing=True)
MODEL_PATH = Path("/models")

image = image.env({"HF_HOME": str(MODEL_PATH)})
