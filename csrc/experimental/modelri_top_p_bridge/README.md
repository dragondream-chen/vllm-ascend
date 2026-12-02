# Optional ModelRI bridge for eager top-p

The bridge implements the device-side overflow decision for the Ascend 950 (A5) pure top-p sampler on R207. Build it inside the same Python and CANN environment that runs the worker. The reference environment uses PyTorch 2.10.0, torch_npu 2.10.0.post7, CANN 9.3.0.P257, Linux AArch64 and a C++17 compiler. The normal vLLM Ascend build does not invoke this script.

## Build and check

Activate the worker's Python environment and load the target CANN toolkit environment. Run these commands from the repository root. The installer places the module in the active Python's platform-specific site-packages directory. The import and dispatch registration checks can run without allocating an NPU.

```bash
bash csrc/experimental/modelri_top_p_bridge/build.sh
python -c 'import modelri_top_p_bridge as m; print(m.torch.ops.dsv41_modelri.select_fallback.default._schema)'
```

For a separate Python import directory, pass `--target "$bridge_dir"` to the installer and add that directory to the worker's `PYTHONPATH`. Pass `--cann-root "$toolkit_dir"` if the toolkit environment does not provide its root.

On an available A5 NPU, run the single-stream branch and output lifetime checks, then run the sampler benchmark against captured post-temperature logits.

```bash
python -m modelri_top_p_bridge.test_bridge --device npu:0
python -m modelri_top_p_bridge.test_bridge_bounded --device npu:0 --cross-stream
python -P tools/bench_device_top_p.py --logits "$post_temperature_logits" --out r5.json
```

The standalone branch test compares all 33,095,680 FP32 bit patterns against the prepared output or native CANN as appropriate. On the reference A5, the single-stream run matched on all eight submissions. The bounded test adds a separate producer stream, waits on its event, drops the inputs and exercises allocator reuse while keeping one warmed consumer. All eight submissions also matched. The original `test_bridge --cross-stream` mode warms two independent ModelRI consumers. Both instances initialized, and the backend later reported an out-of-memory error during ReduceSum kernel initialization. The verified configurations use one warmed consumer per worker.

## Execution contract

* `warmup(device, cap=32)` creates a persistent ModelRI instance and its buffers for the current device and logical PyTorch stream. It synchronizes while testing three branch choices and returns the allocated byte count. R207 reported 680,397,336 bytes per warmed stream on the reference shape.
* `select_fallback(logits, p, ready_result, bad_count, cap=32)` accepts contiguous, same-device dense FP32 logits and ready results shaped `[256, 129280]`, contiguous FP32 `p[256]` and a scalar or one-element int32 count. Inputs use base physical formats. The reference sampler uses post-temperature logits with `k=None` and `p=0.95`.
* For counts 0 through 32, the caller supplies a ready result with every rejected row repaired. For counts above 32 or below zero, the graph executes native full-width `aclnnApplyTopKTopP`. The chosen result has independent storage. Each replay copies three full matrices, totaling 378.75 MiB, plus the probability vector and count.
* The caller establishes normal producer–consumer stream dependencies before use. The backend queues the copies and model execution on the current warmed stream and records the inputs with the allocator. `close(device)` drains and releases that stream's state at shutdown. Each worker builds its own state after process initialization.

## Source correspondence

The following files match the R207 standalone source archive with SHA-256 `9cb9ab03c1f5b7f370575e9854aadba6aeb46dfe16431f58e09e508f9c8e5190` byte for byte. The repository installer calls the original R207 compiler script, verifies dispatch registration and installs the resulting library next to its Python module. The source checkout contains no compiled bridge. The reference service baseline is `1116796f`. A warmed worker reserves 680,397,336 bytes (about 649 MiB) on each device it uses. The sampler permits one consumer stream per worker/device.

| File | SHA-256 |
| --- | --- |
| `build_r207.sh` (archive name `build.sh`) | `14e87c475c47aa6db23b18b67db801f58552a0d7675bb94887b39f75fce5e2a5` |
| `bridge.cpp` | `d6df298eb94bad2728ef47a1c743ce910d1907735be00904e3f4c55b8cd6e99c` |
| `__init__.py` | `7fe39997ca048fd56fbbdb188941b7f9355675ad3b1ecc046f4d90facb8a0500` |
| `test_bridge.py` | `17a00af26a42c4afc3a5663d0a36da38c88ccde6b0694791699f0c4fcb1b4ae7` |

The additional single-consumer, cross-producer test `test_bridge_bounded.py` has SHA-256 `2ccde0625b20a85230125e72fc5d99e6830c9c10355856c3ac105db482cb5c89`.

Building in a clean R207 reference container with the original compiler and source layout produced the same shared library SHA-256, `41216f77300f8f5f22330c129a1bbc928269d7c5d7b37144f8e756524ee43f6e`. A different compiler, toolkit layout or absolute source path can change the binary digest.
