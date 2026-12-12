# homelab branch

`main` mirrors [vllm-project/vllm](https://github.com/vllm-project/vllm) `main`; this branch is `main` plus
the one patch still needed for serving Qwen3.8-27B NVFP4 on a single 32 GB RTX 5090.

| Commit | What | Why it is still needed |
| --- | --- | --- |
| Port selective embedding UVA and avoid redundant PP1 MTP vocabulary loading | `--cpu-offload-params embed_tokens` really offloads the embedding over UVA, and the Qwen3.5-family MTP drafter shares the target model's embedding and LM head instead of loading its own copy | Upstream still builds a separate MTP vocabulary and never offloads `VocabParallelEmbedding`; without it the model takes 17.5 GiB instead of 15.2 GiB and the KV cache drops from ~503K to ~386K tokens |
| tests: mock the device count in the Qwen3.5 MTP vocab test | Keeps the patch's tests running on a single-GPU machine | Upstream now validates the PP size against local GPUs |

No CUDA changes, so the build reuses upstream's compiled kernels:

```
VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT=<nearest upstream commit with a nightly wheel> \
  uv pip install -e . --torch-backend=auto
```

Older work is kept as tags: `archive/recoverssm-20261125` (the RecoverSSM tree served until 2026-12-11),
`archive/v0.30-sm12x-nvfp4kv`, `archive/main-20261117`.

Syncing: `gh repo sync anthonyyya/vllm -b main --force`, then `git rebase upstream/main` on this branch.
