python src/train_llama.py \
  --model_name yentinglin/Llama-3.1-Taiwan-8B \
  --train_json dataset/train.json \
  --public_test_json dataset/public_test.json \
  --out_dir adapter_checkpoint \
  --eval_steps 50
