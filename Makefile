PY ?= python
BASE ?= Qwen/Qwen3.5-4B
ADAPTER ?= runs/shortform-lora
API_MODEL ?= gpt-6-luna
SYNTH ?= data/synthetic/test.jsonl
REAL ?= data/real_forms/labeled.jsonl
GPU_HOURLY ?= 0.80

.PHONY: test data scrape label train predict-base predict-lora predict-api eval serve bench

test:
	$(PY) -m pytest -q

data:
	$(PY) -m shortform.build_dataset --out data/synthetic

scrape:
	$(PY) -m shortform.scrape_greenhouse --out data/real_forms/raw.jsonl --forms 150

label:
	$(PY) -m shortform.label_real --raw data/real_forms/raw.jsonl --out $(REAL) --forms 100

train:
	$(PY) -m shortform.train --config configs/lora.yaml

predict-base:
	$(PY) -m shortform.predict --data $(SYNTH) --model $(BASE) --out preds/base.synth.jsonl
	$(PY) -m shortform.predict --data $(REAL) --model $(BASE) --out preds/base.real.jsonl

predict-lora:
	$(PY) -m shortform.predict --data $(SYNTH) --model $(BASE) --adapter $(ADAPTER) --out preds/lora.synth.jsonl
	$(PY) -m shortform.predict --data $(REAL) --model $(BASE) --adapter $(ADAPTER) --out preds/lora.real.jsonl

predict-api:
	$(PY) -m shortform.predict --backend openai --data $(SYNTH) --model $(API_MODEL) --out preds/api.synth.jsonl
	$(PY) -m shortform.predict --backend openai --data $(REAL) --model $(API_MODEL) --out preds/api.real.jsonl

# GPT-6 Luna list price: $0.10 / 1M input, $0.01 / 1M cached input, $0.50 / 1M output
eval:
	$(PY) -m shortform.evaluate --data $(SYNTH) --out results/synthetic.json \
		--pred base=preds/base.synth.jsonl --pred lora=preds/lora.synth.jsonl \
		--pred $(API_MODEL)=preds/api.synth.jsonl --price $(API_MODEL)=0.10,0.50,0.01
	$(PY) -m shortform.evaluate --data $(REAL) --out results/real.json \
		--pred base=preds/base.real.jsonl --pred lora=preds/lora.real.jsonl \
		--pred $(API_MODEL)=preds/api.real.jsonl --price $(API_MODEL)=0.10,0.50,0.01

serve:
	vllm serve $(BASE) --enable-lora --lora-modules shortform=$(ADAPTER) --max-lora-rank 16 \
		--max-model-len 2048 --limit-mm-per-prompt '{"image": 0, "video": 0}'

bench:
	$(PY) -m shortform.bench --data $(REAL) --model shortform --concurrency 8 \
		--gpu-hourly $(GPU_HOURLY) --out results/bench.json
