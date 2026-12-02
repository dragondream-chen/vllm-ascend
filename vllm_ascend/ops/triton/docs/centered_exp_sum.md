# Centered exponential sum for nucleus sampling

The eager Ascend 950 V2 DeepSelect filter uses this reduction to certify candidate probability mass for pure top-p requests. DeepSelect supplies the first value of each descending row as the maximum. Each program reads up to 8192 contiguous FP32 vocabulary scores, subtracts that maximum in FP32, exponentiates and stores one partial sum. A second reduction reads only the partial sums. At vocabulary size 129280 there are 16 partials per row.

The output has shape `[rows, 1]` and contains `sum(exp(logits - maxima))`. The caller uses the same shift for all candidate scores. No dense probability tensor is allocated. Rows with invalid or non-finite mass take the existing native-filter fallback.

The CPU guard tests and the Ascend 950 operator test in `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_deepselect_topk_topp.py` cover large, exactly representable common shifts.
