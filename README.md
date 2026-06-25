# qwen3-sglang

Run **Qwen3-30B-A3B** (the Qwen3 MoE — 30B total / 3B active) served by
**[SGLang](https://github.com/sgl-project/sglang)** on an NVIDIA A6000 with a
single command — Dockerless, host-native, OpenAI-compatible.

This is an [Ato](https://ato.run) capsule. Ato fetches a pinned SGLang venv
**and** the Hugging Face model snapshot, then runs `sglang.launch_server` as a
host process. Nothing needs to be installed locally beyond an Ato-provisioned
CUDA host.

```sh
ato run qwen3-sglang
```

Then point any OpenAI-compatible client at the reported `app_url`
(`POST /v1/chat/completions`).

## What it is

- **Engine:** SGLang (`engine = "sglang"`, `engine_version = "0.5.9"`), managed
  by Ato — a pinned `sglang[srt]` venv on the torch cu128 wheel index, cached in
  `~/.ato/store/runtimes/sglang/<version>`.
- **Model:** `Qwen/Qwen3-30B-A3B-GPTQ-Int4` — the official Qwen3 MoE build, GPTQ
  4-bit. A single `model.safetensors` (~16.9 GB) + tokenizer (~17 GB total),
  pinned to an immutable commit, per-file sha256-verified, and content-addressed
  in `~/.ato/store/repos/`. 32,768-token native context (131,072 with YaRN).
- **API:** SGLang serves an OpenAI-compatible API. Ato injects an allocated
  `--port`, forces `--host 127.0.0.1`, runs readiness on that port, and reports
  the `app_url`.

### Validated

Validated end-to-end on a real NVIDIA RTX A6000 (Ampere, 48 GB) on
**2026-06-25**: SGLang 0.5.9 served `Qwen/Qwen3-30B-A3B-GPTQ-Int4`
(`gptq_marlin` kernel), `/health` returned 200, and chat completions were
correct (TTFT ~64 ms, ~184 tok/s).

### What actually gets spawned

```
<venv>/bin/python -m sglang.launch_server \
  --model-path <~/.ato/store/repos/sha256-<digest>> \
  --host 127.0.0.1 \
  --mem-fraction-static 0.9 \   # from server_args (tunable)
  --context-length 8192 \       # from server_args (tunable)
  --port <N>                    # injected by the launcher
```

SGLang **auto-detects the GPTQ quant** from the repo's `quantize_config.json`,
so no `--quantization` flag is required by default. Launcher/engine-controlled
flags (`--port`/`-p`, `--host`, `--model-path`/`-m`/`--model`) are **rejected at
manifest validation** so a capsule cannot break readiness, the `app_url`, or the
model wiring. See [`capsule.toml`](./capsule.toml) for what each `server_args`
value does and how to add `--quantization moe_wna16` / `--reasoning-parser
qwen3` / `--tp-size` if the MoE needs them.

## Prerequisites — A6000 / CUDA (required)

SGLang is **CUDA-only**. There is **no CPU / Vulkan / Metal fallback** — the
engine **fails closed** if the host is not CUDA-ready.

- **GPU:** NVIDIA A6000 (Ampere, sm_86, 48 GB) or an equivalent Ampere+ card
  with enough VRAM (GPTQ-Int4 weights ~17 GB + KV cache, comfortably under
  48 GB).
- **OS:** Linux (x86_64) with an NVIDIA driver new enough for the managed venv's
  torch cu128 wheels.
- **Provision + verify the host first:**
  ```sh
  sudo ato runner provision --profile nvidia-cuda
  ato runner doctor      --profile nvidia-cuda
  ```

### Readiness — do not trust `GET /health` alone

SGLang's `GET /health` is a **liveness** probe; in several versions it returns
200 before weight load / CUDA-graph capture finishes. With a ~17 GB MoE the cold
load is multi-minute, so a "ready" `app_url` could 503 on the first request. The
deep-readiness check is **`POST /health_generate`** (note: POST) or **`GET
/get_model_info`** — gate real traffic on one of those.

## Fallback model — Qwen3-32B-AWQ

[`capsule.toml`](./capsule.toml) documents a commented-out fallback to
`Qwen/Qwen3-32B-AWQ` (dense, ~18–20 GB, awq_marlin Ampere path) for hosts where
the GPTQ-Int4 MoE path misbehaves.

## License

MIT — see [LICENSE](./LICENSE). (The model weights and the SGLang runtime carry
their own upstream licenses.)
