# Device-side Top-P replay on Ascend 950

The reference is vLLM Ascend commit `1116796f`, the R207 image and Ascend 950 (A5). The eager experimental entry point `device_top_p(logits, p, select_fallback)` accepts contiguous FP32 post-temperature logits of shape `[256, 129280]` and a contiguous FP32 vector of 256 probabilities on the same device. It consumes no RNG. R4 supplies its stable full-vocabulary mass denominator and candidate-prefix arithmetic. The device applies the same eligibility conditions, including the 1e-5 CDF margins, a strict cutoff between distinct scores, and valid finite candidate values and token IDs.

The direct path writes the original FP32 logits at accepted candidate IDs into a dense tensor initialized to negative infinity. With `direct=False`, the comparison path sorts candidates by original token ID and invokes native CANN on all 256 compact rows with adjusted top-p. It replaces every invalid compact row with finite values, unique in-range IDs and p=0.5 before invoking CANN.

Device prefix sums choose exactly 32 distinct full-width repair rows, placing rejected rows first. Extra slots run native CANN on valid rows. When more than 32 rows fail, `ready` can contain incomplete rows. Every production caller must pass the device scalar `bad_count` and `ready` to the warmed ModelRI bridge, which selects native filtering for the entire batch on overflow and returns its own output. The benchmark-only `prepare_device_top_p` exposes the intermediate.

Set `enable_device_deepselect_top_p=true` in additional configuration to use the direct path on eligible V2 pure top-p calls. It defaults to false. The first sampling stream that warms successfully owns the bridge for that worker and device. The worker logs its persistent allocation. Other consumer streams use native filtering before any candidate kernel is submitted. Exclude that first use from steady-state timing. If the bridge cannot load or warm, the worker warns and uses the original full filter on that stream. Candidate and bridge execution errors after warmup propagate. The optional bridge reserves 680,397,336 bytes (about 649 MiB) per warmed worker/device in the reference R207 image. R4 is available only through the standalone replay benchmark.

Install the [optional ModelRI bridge](../../../../csrc/experimental/modelri_top_p_bridge/README.md) and load matching CANN, torch_npu, Triton and DeepSelect libraries. Warm one consumer stream per worker and device before use. To check native FP32 bit patterns and measure the complete candidate, run the following from the repository root.

```bash
python -P tools/bench_device_top_p.py --logits /capture/post_temp_m256.pt --out /tmp/r5.json
```

The default run also checks 0, 11, 32, 33 and 256 rejected rows, common shifts of ±100000, cut ties, NaN, infinities, small and large p, and a boundary close to the FP32 CDF. Each timing round rotates native, R4, both R5 paths and separate tentative-result and bridge measurements. Wall time includes a final device synchronization. The benchmark also records host submission time. With `--oracle-only` it validates selection against an unconditional native filter plus device `where` and reports tentative-result timings separately. That mode cannot establish an end-to-end R5 speedup.
