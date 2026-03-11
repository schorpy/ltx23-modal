import tempfile
import time
from pathlib import Path

import modal

from app import (
    APP_NAME,
    CHECKPOINT_FILENAME,
    DETAILER_LORA_FILENAME,
    DETAILER_REPO_ID,
    FRAME_RATE,
    GEMMA_REPO_ID,
    MODEL_ID,
    MINUTES,
    MODEL_PATH,
    OUTPUTS_PATH,
    SPATIAL_UPSAMPLER_FILENAME,
    app,
    image,
    model_vol,
    outputs,
)
from utils import get_hf_token, slugify


# ---------------------------------------------------------------------------
# Runtime patches
# ---------------------------------------------------------------------------


def _apply_fuse_loras_patch():
    """Fix circular import: fuse_loras.py -> fp8_cast.py cycle."""
    import re
    from pathlib import Path

    PLACEHOLDER = "___LAZY_FP8___"
    p = Path("/root/LTX-2/packages/ltx-core/src/ltx_core/loader/fuse_loras.py")
    src = p.read_text()

    src = re.sub(r"# _PATCH_FUSE_LORAS_APPLIED\n", "", src)
    src = re.sub(r"(?:_lazy_)+calculate_weight_float8\b", "calculate_weight_float8", src)
    src = src.replace(
        "from ltx_core.quantization.fp8_cast import calculate_weight_float8\n", ""
    )
    src = re.sub(
        r"def calculate_weight_float8\([^)]*\):(?:\n    [^\n]+)+\n\n?",
        "",
        src,
    )
    header = (
        "# _PATCH_FUSE_LORAS_APPLIED\n"
        f"def {PLACEHOLDER}(*args, **kwargs):\n"
        "    from ltx_core.quantization.fp8_cast import calculate_weight_float8 as _f\n"
        "    return _f(*args, **kwargs)\n\n"
    )
    src = header + src.lstrip("\n")
    src = src.replace("calculate_weight_float8(", f"{PLACEHOLDER}(")
    src = src.replace(PLACEHOLDER, "_lazy_calculate_weight_float8")

    p.write_text(src)
    print(f"fuse_loras.py: cleanly patched at runtime ({p})")


# ---------------------------------------------------------------------------
# LTX23 Modal class
# ---------------------------------------------------------------------------


@app.cls(
    image=image,
    volumes={OUTPUTS_PATH: outputs, MODEL_PATH: model_vol},
    gpu="A100-80GB",
    timeout=10 * MINUTES,
    scaledown_window=1 * MINUTES,
)
class LTX23:

    @modal.enter()
    def load_model(self):
        _apply_fuse_loras_patch()

        from huggingface_hub import hf_hub_download, snapshot_download

        model_dir = MODEL_PATH / "ltx23"
        model_dir.mkdir(parents=True, exist_ok=True)
        token = get_hf_token()

        def download(repo_id, filename):
            return hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                cache_dir=str(MODEL_PATH),
                local_dir=str(model_dir),
                token=token,
            )

        self.checkpoint_path = download(MODEL_ID, CHECKPOINT_FILENAME)
        self.spatial_upsampler_path = download(MODEL_ID, SPATIAL_UPSAMPLER_FILENAME)
        self.detailer_lora_path = download(DETAILER_REPO_ID, DETAILER_LORA_FILENAME)

        gemma_root = MODEL_PATH / "gemma"
        snapshot_download(
            repo_id=GEMMA_REPO_ID,
            cache_dir=str(MODEL_PATH),
            local_dir=str(gemma_root),
            token=token,
            allow_patterns=[
                "model*.safetensors",
                "model.safetensors.index.json",
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer.model",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "preprocessor_config.json",
            ],
        )
        self.gemma_root = str(gemma_root)
        self._detailer_loaded = None
        self.pipeline = None
        self._retake_pipeline = None

    # ------------------------------------------------------------------
    # Pipeline management
    # ------------------------------------------------------------------

    def _get_quantization(self):
        import torch
        from ltx_core.quantization import QuantizationPolicy

        major, _ = torch.cuda.get_device_capability()
        gpu_name = torch.cuda.get_device_name()
        if major >= 9:
            print(f"🔧 GPU {gpu_name} supports FP8 — using fp8_cast quantization")
            return QuantizationPolicy.fp8_cast()
        print(f"🔧 GPU {gpu_name} (sm{major}x) does not support fp8e4nv — using bfloat16")
        return None

    def _ensure_pipeline(self, use_detailer_lora: bool):
        """Rebuild generate pipeline only when detailer LoRA state changes."""
        import torch
        from ltx_core.loader import LoraPathStrengthAndSDOps
        from ltx_core.loader.sd_ops import LTXV_LORA_COMFY_RENAMING_MAP
        from ltx_pipelines.distilled import DistilledPipeline

        if self._detailer_loaded == use_detailer_lora and self.pipeline is not None:
            return

        loras = []
        if use_detailer_lora:
            loras.append(
                LoraPathStrengthAndSDOps(
                    self.detailer_lora_path, 1.0, LTXV_LORA_COMFY_RENAMING_MAP
                )
            )

        self.pipeline = DistilledPipeline(
            distilled_checkpoint_path=self.checkpoint_path,
            gemma_root=self.gemma_root,
            spatial_upsampler_path=self.spatial_upsampler_path,
            loras=loras,
            device=torch.device("cuda"),
            quantization=self._get_quantization(),
        )
        self._detailer_loaded = use_detailer_lora

    def _ensure_retake_pipeline(self):
        """Lazy-init retake pipeline."""
        import torch
        from ltx_pipelines.retake import RetakePipeline

        if self._retake_pipeline is None:
            self._retake_pipeline = RetakePipeline(
                checkpoint_path=self.checkpoint_path,
                gemma_root=self.gemma_root,
                loras=[],
                device=torch.device("cuda"),
                quantization=self._get_quantization(),
            )

    # ------------------------------------------------------------------
    # Generate
    # ------------------------------------------------------------------

    @modal.method()
    def generate(
        self,
        prompt,
        num_inference_steps=40,
        num_frames=121,
        width=1536,
        height=1024,
        frame_rate=FRAME_RATE,
        guidance_scale=4.0,
        seed=42,
        use_detailer_lora=False,
        image_bytes: bytes | None = None,
        image_filename: str = "image.png",
        image_strength: float = 1.0,
        enhance_prompt: bool = False,
    ):
        import torch
        from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number
        from ltx_pipelines.utils.args import ImageConditioningInput
        from ltx_pipelines.utils.media_io import encode_video

        self._ensure_pipeline(use_detailer_lora)

        tiling_config = TilingConfig.default()
        video_chunks_number = get_video_chunks_number(num_frames, tiling_config)

        images = []
        tmp_path = None
        if image_bytes:
            suffix = Path(image_filename).suffix or ".png"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(image_bytes)
                tmp_path = tmp_file.name
            images.append(ImageConditioningInput(
                path=tmp_path,
                frame_idx=0,
                strength=image_strength,
            ))

        print("🧠 LTX-2.3: starting DistilledPipeline")
        pipeline_start = time.time()

        mp4_name = slugify(prompt)
        output_path = str(OUTPUTS_PATH / mp4_name)

        if enhance_prompt:
            from ltx_pipelines.utils.helpers import generate_enhanced_prompt
            try:
                prompt = generate_enhanced_prompt(
                    text_encoder=self.pipeline.model_ledger.text_encoder(),
                    prompt=prompt,
                    image_path=tmp_path,
                    seed=seed,
                )
                print(f"✨ Enhanced prompt ({len(prompt.split())} words): {prompt[:120]}...")
            except Exception as e:
                print(f"⚠️  Prompt enhancement failed ({e}), using original prompt")

        MAX_PROMPT_WORDS = 180
        prompt_words = prompt.split()
        if len(prompt_words) > MAX_PROMPT_WORDS:
            prompt = " ".join(prompt_words[:MAX_PROMPT_WORDS])
            print(f"⚠️  Prompt truncated to {MAX_PROMPT_WORDS} words")

        with torch.inference_mode():
            video, audio = self.pipeline(
                prompt=prompt,
                seed=seed,
                height=height,
                width=width,
                num_frames=num_frames,
                frame_rate=frame_rate,
                images=images,
                tiling_config=tiling_config,
                enhance_prompt=False,
            )
            encode_video(
                video=video,
                fps=frame_rate,
                audio=audio,
                output_path=output_path,
                video_chunks_number=video_chunks_number,
            )

        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)

        print(f"🧠 LTX-2.3: pipeline complete in {time.time() - pipeline_start:.2f}s")
        outputs.commit()
        return mp4_name

    # ------------------------------------------------------------------
    # Retake
    # ------------------------------------------------------------------

    @modal.method()
    def retake(
        self,
        video_mp4_name: str,
        prompt: str,
        start_time: float,
        end_time: float,
        seed: int = 42,
        distilled: bool = True,
        regenerate_audio: bool = True,
        enhance_prompt: bool = False,
    ):
        import torch
        from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number
        from ltx_pipelines.utils.media_io import encode_video, get_videostream_metadata

        self._ensure_retake_pipeline()

        video_path = str(OUTPUTS_PATH / video_mp4_name)
        mp4_name = slugify(prompt)
        output_path = str(OUTPUTS_PATH / mp4_name)

        tiling_config = TilingConfig.default()
        fps, num_frames, _, _ = get_videostream_metadata(video_path)
        video_chunks_number = get_video_chunks_number(num_frames, tiling_config)

        with torch.inference_mode():
            video_iter, audio = self._retake_pipeline(
                video_path=video_path,
                prompt=prompt,
                start_time=start_time,
                end_time=end_time,
                seed=seed,
                distilled=distilled,
                regenerate_audio=regenerate_audio,
                enhance_prompt=enhance_prompt,
                tiling_config=tiling_config,
            )
            encode_video(
                video=video_iter,
                fps=int(fps),
                audio=audio,
                output_path=output_path,
                video_chunks_number=video_chunks_number,
            )

        outputs.commit()
        return mp4_name
