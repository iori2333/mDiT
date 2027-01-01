# Resident image sessions

A resident model belongs to a loaded recipe. Single-process CLI batches and
the server can retain weights between calls. Separate invocations of
`mdit generate` cannot share a CUDA context. Use `--residency dit_resident`
to override the single-batch CLI's default partitioning.

| Recipe family | Modes | Starting point on a 16 GiB GPU |
| --- | --- | --- |
| Qwen-Image 2.1 | stage_partitioned, dit_resident | dit_resident |
| Krea 2 | stage_partitioned, dit_resident, all_resident | dit_resident |
| FLUX.3 Klein | stage_partitioned, dit_resident, all_resident | all_resident if memory permits |
| MOSS-Image | stage_partitioned, dit_resident, all_resident | all_resident if memory permits |

Memory needs vary with model files, image size, batch size, adapters and other
GPU users. Reduce residency if necessary. Unload via `POST /v1/recipes/unload`.
A recipe load replaces the old slot. Loading also cancels outstanding work, so
avoid calling load for each image. The optional Python example starts a private
loopback server on an ephemeral port. Call it from one serial worker and use a
context manager. It compares the recipe, residency and full models dictionary
(including ordered LoRAs and strengths) and unloads before a switch. Manually
unload if replacing weight files in place. Use separate output directories for
independent users. The server and client assume a trusted local machine.

## Qwen-Image 2.1

See [the recipe](../recipes/qwen_image21/README.md) for files, adapters and editing.

The first generation populates device weights lazily. In dit_resident mode
the recipe retains DiT, adapters and VAE weights. A single entry stores the
last text-only context by token IDs and prompt cut. Seeds, output size and
step count can vary. A different prompt runs the text encoder again with
layer-wise eviction. Image edits always re-encode their references. Each
generation builds its own diffusion state and KV cache. Interrupted work
discards partially populated buffers. Unload drops the session. CUDA runtime
overhead may remain until the process exits.

## Reproduce

Install `websocket-client` in a Python 3 environment. After building mDiT,
run from the repository root. On Windows use the .exe path.

```sh
python -m unittest discover -s examples -p test_resident_session.py
python examples/benchmark_residency.py --exe target/release/mdit \
  --models-dir models --output output examples/qwen_image21_t2i_request.example.json
```

To compare the accelerated presets, make three copies with these settings
and pass all four filenames as positional arguments.

| Steps | Single adapter under loras/ (strength 1) |
| --- | --- |
| 4 | Qwen-Image-2.1-Fun-Acc-4Step.safetensors |
| 6 | p_q_image_2.1_6_steps_v0.2_comfyui_bf16.safetensors |
| 8 | p_q_image_2.1_8_steps_v0.1_comfyui_bf16.safetensors |
| 40 | none |

The script prints JSON Lines. Per file it runs seeds 42, 43, 44 and 42
and unloads. Report the first request separately from the median of the
following three. Client time includes loading on the first request, WebSocket
setup, inference, image encoding and saving. The first file also starts the
server. Keep file cache conditions and GPU load in mind. The repeated seed
checks for stale state. Compare the actual images as well as timings.

## Opt-in GPU regression

Set MDIT_TEST_EXE to the executable and MDIT_TEST_MODELS to the model root,
then run `python -m unittest discover -s examples -p test_qwen21_gpu.py`
with Pillow and websocket-client installed. The test uses the standard
Fun-Acc filename above, writes only to a temporary output directory and
tests high seed bits, same-seed replay, partial QKV tiles across residency modes,
warm schedule validation, cancellation and recovery. No weights are downloaded.
