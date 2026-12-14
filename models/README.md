# `open-dj` Open-Weight Neural Beat & Downbeat Models

`opendj-analyzer` uses a **persistent `ort` 2.0 + CoreML/ANE (macOS) / CPU** runtime (`OnnxBeatEngine` + `OnnxBeatBatcher`) that loads the neural beat/downbeat model **once at startup** and packs **16–32 concurrent tracks** per inference pass (ADR 0004).

When no ONNX model path is configured, `opendj-analyzer` automatically falls back to the 100% offline clean-room multi-band spectral-flux `DspBeatTracker`, feeding the exact same Normal (RANSAC + WLS + onset snap) and Dynamic (Bar-Pointer Viterbi/DBN) post-processors.

## Recommended Open-Weight Model: Beat This! (MIT License)

- **Upstream project:** `CPJKU/beat_this` (ISMIR 2024, MIT License)
- **Target artifact:** `models/beat_this_fp16.onnx` (FP16 internal weights with FP32 I/O boundaries so `CoreML` `MLProgram` compiles cleanly onto Apple Silicon ANE/GPU)

## Exact ONNX Tensor Contract

| Tensor | Name | Dtype | Shape | Semantics |
|---|---|---|---|---|
| Input | `mel_spec` | `float32` | `[B, T, 128]` | Log-Mel spectrogram at **50 fps**, 128 Mel bins (`30 Hz .. 11,000 Hz`), `ln(1.0 + 1000.0 * mel_energy)` |
| Output | `activations` | `float32` | `[B, T, 2]` | Frame-aligned `[beat, downbeat]` logits or `[0, 1]` probabilities (`OnnxBeatEngine` auto-applies sigmoid when logits fall outside `[0, 1]`) |

## Exporting Beat This! to FP16 ONNX Locally

```bash
python3 -m venv .venv-export
source .venv-export/bin/activate
pip install torch onnx onnxconverter-common beat_this

python3 - <<'PY'
import torch
from beat_this.inference import load_model
import onnx
from onnxconverter_common import float16

class BeatThisOnnxWrapper(torch.nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, mel_spec):
        out = self.core(mel_spec)
        # Stack [B, T] beat & downbeat logits -> [B, T, 2]
        return torch.stack([out["beat"], out["downbeat"]], dim=-1)

model = BeatThisOnnxWrapper(load_model("final0", device="cpu")).eval()
dummy = torch.zeros(1, 500, 128, dtype=torch.float32)

torch.onnx.export(
    model,
    dummy,
    "models/beat_this_fp32.onnx",
    input_names=["mel_spec"],
    output_names=["activations"],
    dynamic_axes={"mel_spec": {0: "batch", 1: "time"}, "activations": {0: "batch", 1: "time"}},
    opset_version=17,
)

fp32_model = onnx.load("models/beat_this_fp32.onnx")
fp16_model = float16.convert_float_to_float16(fp32_model, keep_io_types=True)
onnx.save(fp16_model, "models/beat_this_fp16.onnx")
PY

shasum -a 256 models/beat_this_fp16.onnx
```

## Downloading & Verifying Pre-Exported Weights

Use [`models/fetch_beat_model.sh`](fetch_beat_model.sh) with a hosted model URL and expected SHA-256 checksum:

```bash
OPENDJ_BEAT_MODEL_URL="https://example.invalid/beat_this_fp16.onnx" \
OPENDJ_BEAT_MODEL_SHA256="<64-hex-sha256>" \
  ./models/fetch_beat_model.sh
```
