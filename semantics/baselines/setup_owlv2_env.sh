#!/usr/bin/env bash
# owlv2 conda env for the OWLv2 verifier (never touches kitchen). Caches stay inside ~/Radiance.
# In the repo since 7 Dec 2026 (was ~/Radiance/third_party/setup_owlv2_env.sh). semantic_pipeline.py's owl step runs
# semantics/baselines/owl_features.py with this env's python (or $RADIANCE_OWLV2_PYTHON).
set -e
export PIP_CACHE_DIR=~/Radiance/third_party/pip_cache HF_HOME=~/Radiance/third_party/hf_cache PYTHONNOUSERSITE=1
C=~/Radiance/figs/miniconda3/bin/conda
$C create -y -n owlv2 python=3.10
P=~/Radiance/figs/miniconda3/envs/owlv2/bin/python
$P -m pip install --no-user torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
$P -m pip install --no-user "transformers==4.44.2" "numpy<2" pillow scipy safetensors
# SigLIP probe (11 Dec 2026, scripts/siglip_score.py): the SigLIP tokenizer needs sentencepiece and protobuf
$P -m pip install --no-user --no-deps sentencepiece "protobuf<5"
$P -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"
$P -c "from transformers import Owlv2Processor, Owlv2ForObjectDetection as M; M.from_pretrained('google/owlv2-base-patch16-ensemble'); Owlv2Processor.from_pretrained('google/owlv2-base-patch16-ensemble'); print('weights ok')"
echo SETUP_DONE
