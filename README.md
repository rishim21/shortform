# Shortform

A small open model fine-tuned to fill out job application fields from a candidate profile, and to answer `UNKNOWN` when the profile doesn't contain the answer instead of guessing.

Qwen3.5-4B + LoRA, trained with TRL and PEFT, served with vLLM. Evaluated on real application forms pulled from public Greenhouse job boards and compared against the base model and GPT-6 Luna.

## Task

Input: a candidate profile (JSON) and one form field (label, input type, options, optional format).
Output: the value to enter, copied exactly from the options for select fields, or `UNKNOWN`.

```
Candidate profile:
{"name":{"first":"Grace","last":"Sato"},"contact":{...},"education":[...],"demographics":{"gender":"Prefer not to say"},...}

Field: Gender
Type: single select
Options:
- Male
- Female
- Non-binary
- Decline to self-identify
```
```
Decline to self-identify
```

`UNKNOWN` is the correct answer when the fact isn't in the profile (no GPA listed, no clearance info), and for anything the candidate has to decide or write themselves ("Why do you want to work at X?", "Do you consent to a background check?"). A form filler that guesses on these is worse than one that leaves them blank.

## Results

<!-- Fill in from results/*.json after running the pipeline below. -->

Real forms: N forms / N fields from public Greenhouse job boards, held out from training.

| Model | Exact match | Answerable acc. | UNKNOWN recall | UNKNOWN precision | $/form |
|---|---|---|---|---|---|
| Qwen3.5-4B (base) | | | | | |
| Qwen3.5-4B + LoRA | | | | | |
| GPT-6 Luna | | | | | |

Serving (vLLM, one GPU, 8 concurrent requests): p50 / p95 latency per field, $/form.

## Data

**Training data is synthetic, labels are exact.** `shortform/profiles.py` generates candidate profiles where optional facts are randomly missing. `shortform/fields.py` is a catalog of 50 kinds of application questions with 216 wordings, the input types each appears as, and 52 option lists modeled on what ATS forms actually use (EEO wording, yes/no variants, experience ranges, degree lists). Gold answers are computed by code, so there's no labeling noise. Defaults: 12,000 train / 600 val / 1,500 test examples, about 32% of them `UNKNOWN`.

To check generalization rather than memorization:
- train, val and test use different profiles
- every fourth wording of each question never appears in training
- the real-form eval set uses questions written by real companies

**Real-form eval set.** `scrape_greenhouse.py` downloads application form definitions (labels, input types, options) from the public Greenhouse Job Board API. Each form is paired with a synthetic profile, and every field is labeled by hand with `label_real.py`, which shows a suggested answer to accept or correct. Only form structure is downloaded; nothing is submitted.

## Metrics

- **Exact match**: after normalizing case and whitespace, comparing numbers by value (`$145,000` = `145000`), dates by parts (`05/2027` = `May 2027`), and multi-select answers as sets.
- **Answerable accuracy**: exact match on fields whose gold answer isn't `UNKNOWN`.
- **UNKNOWN recall / precision**: how often the model flags fields it should flag, and how often its flags are right.
- **$/form**: API token cost for hosted models; GPU-hours × hourly price for the self-hosted model.

## Running it

Linux or WSL2 (vLLM doesn't run on native Windows). Python 3.10+. RTX 50-series cards need a PyTorch build for CUDA 12.8 or newer.

```bash
pip install -e ".[train,serve,dev]"
make test            # unit tests, CPU only
```

**1. Data**
```bash
make data            # synthetic train/val/test -> data/synthetic/
make scrape          # real forms -> data/real_forms/raw.jsonl
make label           # hand-label -> data/real_forms/labeled.jsonl (resumable)
```

**2. Train** (bf16 LoRA on a 16 GB GPU; settings in `configs/lora.yaml`)
```bash
make train           # adapter -> runs/shortform-lora/
```
Installing `flash-linear-attention` and `causal-conv1d` speeds up Qwen3.5's linear-attention layers a lot; without them transformers falls back to a slow path.

**3. Evaluate**
```bash
make predict-base predict-lora           # local, vLLM
OPENAI_API_KEY=... make predict-api      # GPT-6 Luna baseline
make eval                                # prints the table, writes results/*.json
```

**4. Serve and benchmark**
```bash
make serve                               # vLLM with the adapter, in one terminal
make bench GPU_HOURLY=0.80               # in another; set to what your GPU costs per hour
```
LoRA only targets the standard attention and MLP projections because vLLM can't load adapters on Qwen3.5's Gated DeltaNet projections. If your vLLM version still won't serve the adapter, `python -m shortform.merge` writes a merged model to serve instead.

Prompts put the profile before the field, so all fields on one form share a prefix and vLLM's prefix cache skips most of the prompt after the first field.

## Layout

```
shortform/
  profiles.py           synthetic candidate profiles
  fields.py             question catalog, option lists, answer rules
  prompt.py             prompt format shared by training, eval and serving
  build_dataset.py      synthetic train/val/test
  scrape_greenhouse.py  real forms from public job boards
  label_real.py         labeling CLI for the real eval set
  train.py              LoRA SFT (TRL + PEFT)
  predict.py            batch inference: vLLM or any OpenAI-compatible API
  evaluate.py           metrics and cost
  bench.py              latency / throughput against a vLLM server
  merge.py              merge adapter into base weights
configs/lora.yaml
tests/
```

## Limitations

- Profiles are synthetic. Real profiles are messier (free-text resumes, conflicting dates).
- US-centric: work authorization, EEO questions and phone formats follow US forms.
- One field per request. Batching a whole form into one prompt would cut cost further but makes partial failures harder to handle.
- File uploads and free-text essays are out of scope; essays are flagged `UNKNOWN` on purpose.
