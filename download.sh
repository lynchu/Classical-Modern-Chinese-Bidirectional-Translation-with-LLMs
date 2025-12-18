#!/usr/bin/env bash
# ADL HW2 — download.sh
# Purpose: create folder adapter_checkpoint/ and download LoRA adapter files.

set -euo pipefail

echo "[INFO] Creating adapter_checkpoint directory..."
mkdir -p adapter_checkpoint

echo "[INFO] Downloading adapter_config.json ..."
gdown --id "13F0eieMqJGI7TA6cb3wtSeXCtOTExACU" -O adapter_checkpoint/adapter_config.json

echo "[INFO] Downloading adapter_model.safetensors ..."
gdown --id "1ZgeWjX8NOKefxXj8UPnpoK5CdaS3QK_v" -O adapter_checkpoint/adapter_model.safetensors

echo "[OK] All files downloaded under adapter_checkpoint/"
