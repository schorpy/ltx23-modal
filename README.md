# LTX 2.3 on Modal

Run LTX-Video 2.3 on [Modal](https://modal.com) with a local UI served at `localhost:5173`.

---

## Prerequisites

### 1. Create a Modal Account

Sign up for a free account at [modal.com](https://modal.com).

### 2. Install the Modal Client

```bash
pip install modal
```

### 3. Accept the Gemma License

Gemma is used as part of this pipeline. Agree to the terms on Hugging Face before pulling the weights:
👉 [google/gemma-3-12b-it-qat-q4_0-unquantized](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized)

### 4. Create a Hugging Face Token

Generate a token with **read** permissions at [huggingface.co](https://huggingface.co/settings/tokens), then add it to a `.env` file:

```bash
# .env  (see env.example for reference)
HF_TOKEN="hf_..."
```

### 5. Save the Token as a Modal Secret

This command reads your `HF_TOKEN` from the `.env` file and registers it as a Modal secret so it's available to your Modal functions at runtime without being hardcoded in your source code.

Run this from your project root:

```bash
modal secret create HF_TOKEN HF_TOKEN="$(python - <<'PY'
from pathlib import Path
for line in Path(".env").read_text().splitlines():
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        continue
    key, value = line.split("=", 1)
    if key.strip() == "HF_TOKEN":
        print(value.strip().strip('"').strip("'"))
        break
PY
)"
```

---

## Setup

Create and activate a virtual environment, then install dependencies and authenticate with Modal:

```bash
python3 -m venv venv
source venv/bin/activate
pip install modal
modal setup
```

---

## Running

### Development (live reload)

```bash
modal serve modal/app.py
```

### Production deploy

```bash
modal deploy
```

### Run the UI

Activate the virtual environment:

```bash
source venv/bin/activate
```

Start the UI server:

```bash
python3 serve.py
```

Open the application in your browser:

```
http://localhost:5173
```

---

## Project Structure

```
.
├── modal/
│   └── app.py
├── outputs/
├── serve.py
├── .env
├── env.example
├── README.md
└── venv/
```

---

## Configuration

### Changing the GPU

The default GPU is `A100-80GB`. To use a different GPU, open `modal/model.py` and update the `gpu` parameter in the `@app.cls` decorator:

```python
@app.cls(
    image=image,
    volumes={OUTPUTS_PATH: outputs, MODEL_PATH: model_vol},
    gpu="A100-80GB",  # Change this value
    timeout=10 * MINUTES,
    scaledown_window=1 * MINUTES,
)
```

Available options on Modal:

| GPU | VRAM | Price/sec | Price/min |
|-----|------|-----------|-----------|
| `T4` | 16 GB | $0.000164 | ~$0.01 |
| `L4` | 24 GB | $0.000222 | ~$0.01 |
| `A10G` | 24 GB | $0.000306 | ~$0.02 |
| `L40S` | 48 GB | $0.000542 | ~$0.03 |
| `A100-40GB` | 40 GB | $0.000583 | ~$0.03 |
| `A100-80GB` | 80 GB | $0.000694 | ~$0.04 |
| `RTX-PRO-6000` | 96 GB | $0.000842 | ~$0.05 |
| `H100` | 80 GB | $0.001097 | ~$0.07 |
| `H200` | 141 GB | $0.001261 | ~$0.08 |
| `B200` | 192 GB | $0.001736 | ~$0.10 |

> LTX-Video 2.3 22B requires at least **40 GB VRAM**. `A100-40GB`, `L40S`, `A100-80GB`, and `H100` are all viable options.

### Scaledown Window

`scaledown_window` controls how long Modal keeps the container alive after the last request before shutting it down.

```python
scaledown_window=1 * MINUTES,  # Keep alive for 1 minute after last request
```

Since LTX-Video 2.3 takes time to load model weights into GPU memory on cold start, a longer `scaledown_window` means subsequent requests are served faster by reusing the already-warm container. The tradeoff is cost — you're billed for idle GPU time during the window.

| Value | Behaviour |
|-------|-----------|
| `0` | Container shuts down immediately after each request |
| `1 * MINUTES` | Default — short warm window, low idle cost |
| `5 * MINUTES` | Good for interactive use with frequent generations |
| `10 * MINUTES` | Keeps GPU hot for extended sessions |

> Increase this if you're actively generating and want to avoid cold starts. Lower it (or set to `0`) to minimize costs when usage is infrequent.

---

## Notes

- Make sure your Hugging Face token has access to both the LTX-Video and Gemma model weights.
- Modal Secrets are used so that tokens are never exposed in code.
- If you update `.env`, remember to update the Modal secret as well.