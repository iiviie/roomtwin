#!/usr/bin/env bash
# Optional: the image-to-3D generator and SAM 2.1 for roomtwin/softmesh (about 5.2 GB in work/, 1 GB in envs/objgen).
# MIDI-3D: Apache-2.0, https://github.com/VAST-AI-Research/MIDI-3D. SAM 2.1: Apache-2.0, https://huggingface.co/facebook/sam2.1-hiera-small
set -euo pipefail
cd "$(dirname "$0")/../.."; home=${ROOMTWIN_MIDI:-work/research-objects/gen}
[ -d envs/objgen ] || uv venv --python 3.12 envs/objgen
uv pip install --python envs/objgen torch torchvision "transformers==4.57.1" "diffusers==0.32.2" einops trimesh scikit-image \
  opencv-python-headless safetensors huggingface_hub accelerate peft omegaconf scipy pillow
mkdir -p "$home"; [ -d "$home/MIDI-3D" ] || git clone --depth 1 https://github.com/VAST-AI-Research/MIDI-3D "$home/MIDI-3D"
envs/objgen/bin/hf download VAST-AI/MIDI-3D --local-dir "$home/weights/MIDI-3D"
envs/objgen/bin/hf download facebook/sam2.1-hiera-small model.safetensors config.json preprocessor_config.json processor_config.json \
  --local-dir "$home/weights/sam2.1-small"
