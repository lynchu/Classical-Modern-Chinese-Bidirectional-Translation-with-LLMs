# Applied Deep Learning HW2: Instruction Tuning on Classical Chinese

This repo fine-tunes LLMs with LoRA and QLoRA configurations for bidirectional transformation between Classical Chinese (文言文) and Modern/Traditional Chinese (白話/現代文), evaluates zero-shot / few-shot perplexity, and compares a `Qwen-3-4B` baseline with `Llama-3.1-Taiwan-8B`.

## Project structure
```text
.
├── dataset/
│   ├── private_test.json
│   ├── public_test.json
│   └── train.json
├── outputs/                     # prediction.json will be saved here
├── src/
│   ├── inference.py
│   ├── ppl.py
│   ├── ppl_shots.py             # perplexity for zero-shot and few-shot prompt case
│   ├── train_llama.py           # Llama-3.1-Taiwan fine-tuning entry
│   └── train.py                 # Qwen/Qwen3-4B fine-tuning entry
|
├── utils.py                     # prompt builders, 4-bit config, etc.
├── shots.json                   # few-shot exemplars for ppl_shots.py
├── download.sh                  # environment/model/data bootstrap
├── run.sh                       # one-shot “download → run” script
├── train.sh                     # convenience wrapper for Qwen training  
├── train_llama.sh               # convenience wrapper for Taiwan-Llama    
└── README.md

```

## Reconstruct Quick Start Guide
- Create Python 3.10 virtual environment and install dependencies
```
# Create and activate virtual environment
python3.10 -m venv adl_hw2
source adl_hw2/bin/activate 

pip install --upgrade pip
pip install -r requirements.txt
```

- Download `adapter_config.json` and `adapter_model.safetensors` under `adapter_checkpoint` directory.

```
bash download.sh
```
- Reproduce the results end-to-end, save the model output `r14922040_predictions.json` under `outputs` directory.
```
bash run.sh Qwen/Qwen3-4B adapter_checkpoint/ dataset/public_test.json outputs/
```

After completion, check:
```text
outputs/
  └──  predictions.json         # model predictions on test dataset
```
## What do the training helpers do?
### train.sh (Qwen/Qwen3-4B)
This wrapper launches the QLoRA fine-tuning on Qwen 3-4B with your training and public test JSONs:
```python
python src/train.py --train_json dataset/train.json \
    --public_test_json dataset/public_test.json
```

### train_llama.sh (Llama-3.1-Taiwan-8B)
This wrapper launches an equivalent run using `yentinglin/Llama-3.1-Taiwan-8B`:
```python
python src/train_llama.py \
  --model_name yentinglin/Llama-3.1-Taiwan-8B \
  --train_json dataset/train.json \
  --public_test_json dataset/public_test.json \
  --out_dir adapter_checkpoint \
  --eval_steps 50
```





