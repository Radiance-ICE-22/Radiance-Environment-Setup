#!/usr/bin/env bash
# venv for the VLM judge probe (24 Dec 2026): borrows torch 2.3.1 from the owlv2 conda env read-only, adds a newer transformers.
set -e
export PIP_CACHE_DIR=~/Radiance/third_party/pip_cache HF_HOME=~/Radiance/third_party/hf_cache PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1
B=~/Radiance/figs/miniconda3/envs/owlv2/bin/python; V=~/Radiance/third_party/vlm_venv
[ -d $V ] || $B -m venv --system-site-packages $V
$V/bin/python -m pip install -q "transformers==4.57.1" "accelerate==1.10.1" "numpy<2"
$V/bin/python - <<'P'
import torch, transformers, numpy
print('torch', torch.__version__, torch.cuda.is_available(), 'transformers', transformers.__version__, 'numpy', numpy.__version__)
from huggingface_hub import snapshot_download
print(snapshot_download('Qwen/Qwen3-VL-2B-Instruct', revision='89644892e4d85e24eaac8bacfd4f463576704203', cache_dir=__import__('os').path.expanduser('~/Radiance/third_party/hf_cache/hub')))
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
print('import ok')
P
$B -c "import transformers; print('owlv2 env still', transformers.__version__)"
echo SETUP_DONE
