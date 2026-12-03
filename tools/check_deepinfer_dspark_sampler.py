# SPDX-License-Identifier: Apache-2.0
"""Write an oracle in DeepInfer; compare it inside the Ascend worker image."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch_npu  # noqa: F401


def replay(reference):
    from deep_select.interface import topk

    n, steps, width, vocab = 8, 3, 1024, 129280
    generator = torch.Generator().manual_seed(1729)
    rand = lambda *shape: torch.randn(shape, generator=generator)
    base = rand(n, vocab)
    states = SimpleNamespace()
    for name, values in dict(
        temperature=[0.0] + [0.3] * (n - 1), top_p=[0.95] * n, top_k=[vocab] * n, seeds=list(range(1202, 1202 + n))
    ).items():
        dtype = torch.int64 if name == "seeds" else torch.int32 if name == "top_k" else torch.float32
        setattr(states, name, SimpleNamespace(gpu=torch.tensor(values, dtype=dtype, device="npu")))
    req = torch.arange(n, device="npu")
    basepos = req.int() + 131072
    results = {}
    if reference:
        from deepinfer.model_executor.layers.sampler_utils import process_sampling
        from deepinfer.model_executor.layers.tilelang_ops.fused_sample import fused_sample
        from deepinfer.model_executor.sampling_inputs import LogitsTransformInputs, SamplingKernelInputs
        from deepinfer.sampling_params import SamplingParams

        params = [SamplingParams(temperature=t, top_p=0.95) for t in states.temperature.gpu.tolist()]
        temperature = torch.tensor([s.temperature for s in params], device="npu")
        top_p = torch.tensor([s.top_p for s in params], device="npu")

        def inputs(rows, pos):
            return SamplingKernelInputs(
                LogitsTransformInputs(temperature[rows], top_p[rows], torch.full_like(pos, -1)),
                states.seeds.gpu[rows].view(torch.uint64),
                pos.int(),
            )
    else:
        from vllm_ascend.worker.v2.sample.deepinfer_sampler import DeepInferSampler

        states.min_p = SimpleNamespace(np=np.zeros(n))
        impl = DeepInferSampler(
            SimpleNamespace(
                sampling_states=states,
                needs_logits_processing=np.zeros(n, dtype=bool),
                get_logprobs_dims=lambda reqs: None,
                return_sampling_mask=False,
            ),
            SimpleNamespace(num_speculative_steps=steps, max_num_reqs=n, vocab_size=vocab, device="npu"),
            SimpleNamespace(synthetic_conditional_rates=None),
        )
    all_ids, all_logp, all_tokens = [], [], []
    for step in range(steps):
        logits = (base + 0.1 * rand(n, vocab)).npu()
        logits[0, :2] = 10  # Exact tie with near-zero temperature.
        if reference:
            values, ids = topk(logits, width, False, indices_type=torch.int32)
            prob, tok, _, _ = fused_sample(
                values, inputs(req, basepos), tag="mtp", token_index=ids, sample_position_delta=step + 1
            )
        else:
            tok = impl.proposal(logits, req, basepos + step + 1, step).int()
            indices = req * steps + step
            ids, prob = impl.ids[indices], impl.logp[indices]
        all_ids.append(ids)
        all_logp.append(prob)
        all_tokens.append(tok)
        results[f"draft-{step}"] = [ids.cpu(), prob.cpu(), tok.cpu()]
    rows = req.repeat_interleave(steps + 1)
    local = torch.arange(steps + 1, device="npu", dtype=torch.int32).repeat(n)
    positions = basepos[rows] + local * 10000019
    x = base.repeat_interleave(steps + 1, dim=0)
    x[n * 2 :] *= -1  # Force some disjoint candidate sets and rejected drafts.
    x = x.npu()
    x[: steps + 1, :2] = 10
    verify = local < steps
    read = torch.where(verify, rows * steps + local, 0).int()
    if reference:
        probs, ids, tok, accept, _ = process_sampling(
            x,
            inputs(rows, positions),
            width,
            is_verify=verify,
            last_nextn_token_logprobs=torch.stack(all_logp, 1).flatten(0, 1).contiguous(),
            last_nextn_token_logprobs_index=torch.stack(all_ids, 1).flatten(0, 1).contiguous(),
            draft_token_ids_pool=torch.stack(all_tokens, 1).flatten(),
            mtp_info_read_rows=read,
        )
        tok = ids.gather(1, tok.long()[:, None]).flatten()
    else:
        probs, ids, tok, accept = impl.run_kernel(x, rows, positions, verify=verify, read=read)
    results["target"] = [ids.cpu(), probs.cpu(), tok.cpu(), accept.cpu()[verify.cpu()]]
    drafts = torch.stack(all_tokens, 1)
    if reference:
        output = torch.full((n, steps + 1), -1, dtype=torch.int64)
        counts = torch.zeros(n, dtype=torch.int32)
        keep, chosen, proposed = accept.cpu().view(n, -1), tok.cpu().view(n, -1), drafts.cpu()
        for req_id in range(n):
            for i in range(steps + 1):
                counts[req_id] += 1
                if i == steps or not keep[req_id, i]:
                    output[req_id, i] = chosen[req_id, i]
                    break
                output[req_id, i] = proposed[req_id, i]
    else:
        batch_tokens = torch.cat((torch.zeros_like(drafts[:, :1]), drafts), dim=1).flatten()
        cu = torch.arange(n + 1, device="npu", dtype=torch.int32) * (steps + 1)
        _, output, counts = impl.verify(
            x, None, batch_tokens, basepos[rows] - 1 + local, cu, req, np.arange(n), rows, local, np.zeros(n, dtype=int)
        )
    results["emitted"] = [output.cpu(), counts.cpu()]
    print("verified rows", verify.sum().item(), "accepted", accept[verify].sum().item())
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reference", "check"))
    parser.add_argument("oracle", type=Path)
    args = parser.parse_args()
    actual = replay(args.mode == "reference")
    if args.mode == "reference":
        torch.save(actual, args.oracle)
    else:
        expected = torch.load(args.oracle, weights_only=True)
        for key, arrays in actual.items():
            for index, (got, wanted) in enumerate(zip(arrays, expected[key], strict=True)):
                if not torch.equal(got.view(torch.uint8), wanted.view(torch.uint8)):
                    raise AssertionError(f"{key} output {index} differs in {(got != wanted).sum().item()} elements")
        print("DeepInfer sampling replay matched bit-for-bit.")
