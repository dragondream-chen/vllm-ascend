# DeepInfer DSpark sampling on Ascend 950

Use this mode for a full-vocabulary DSpark target and draft head when the serving contract calls for DeepInfer's `sampler_force_topk=1024`. It computes both distributions over their respective 1024 candidates, even for requests with unrestricted top-k. Real verification aligns proposal IDs and accounts for probability outside the target candidates. Synthetic verification uses the vLLM acceptance schedule for benchmarking.

Install the four upstream Ascend kernel source files into the worker Python environment from DeepInfer commit `700814822b63fd04b73146b7deb346380cd90351`. The installer checks the source digests. The R207 image already supplies DeepSelect, TileLang and tile_kernels.

```bash
python tools/install_deepinfer_sampler.py /path/to/DeepInfer
```

Set `--additional-config '{"enable_deepinfer_dspark_sampler":true}'` on the prefill and decode workers. For example, a request with `temperature=0.3`, `top_p=0.95` and `top_k=-1` selects 1024 candidates, then applies temperature and nucleus sampling within that set. Both parameters are per request. At temperatures below `1e-5`, the sampler follows DeepInfer by using `temperature=1e-5` and `top_p=1`. A direct replay checks all three proposal steps and target verification from identical logits, request seeds and positions in the two environments.

```bash
# In the original DeepInfer environment, with the check script mounted:
python tools/check_deepinfer_dspark_sampler.py reference /shared/oracle.pt
# In the vLLM Ascend environment:
python -P tools/check_deepinfer_dspark_sampler.py check /shared/oracle.pt
```
