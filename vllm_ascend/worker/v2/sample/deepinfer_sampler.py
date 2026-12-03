# SPDX-License-Identifier: Apache-2.0
"""DeepInfer force_topk target and DSpark proposal sampling on Ascend 950."""

import numpy as np
import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.sampler import LogitsContext

WIDTH = 1024
POSITION_HASH = 10000019
MTP_SEED_OFFSET = 1000000007


def install_deepinfer_sampler(runner):
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
    from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator

    spec = runner.speculator
    if not isinstance(spec, AscendDSparkSpeculator) or not get_current_hardware_profile().supports(
        HardwareCapability.DEEPSELECT_TOP_K_TOP_P
    ):
        raise ValueError("DeepInfer DSpark sampling requires the Ascend 950 V2 DSpark worker.")
    if runner.ascend_config.enable_device_deepselect_top_p:
        raise ValueError("Select one of the DeepInfer sampler and the full-vocabulary Top-P filter.")
    if getattr(spec, "_draft_topk", None) or getattr(spec.model, "draft_id_to_target_id", None) is not None:
        raise ValueError("DeepInfer DSpark sampling requires a full, shared target and draft vocabulary.")
    if getattr(runner.sampler, "trace_replay_state", None) is not None or getattr(
        runner.sampler, "watermark_key", None
    ):
        raise ValueError("Trace replay and watermarking are unsupported with DeepInfer sampling.")
    rejection = runner.rejection_sampler
    if rejection and (rejection.use_block_verification or rejection.fly_window_size):
        raise ValueError("DeepInfer sampling uses token-wise verification.")
    impl = DeepInferSampler(runner.sampler, spec, rejection)
    runner.sampler.sample = impl.sample
    if rejection is not None:
        rejection._verify = impl.verify
    spec.deepinfer_sampler = impl
    spec._sharded_sequential_comm = None
    spec._fuse_markov_bias = False


@triton.jit
def _pack_verified(
    cu,
    candidates,
    accepts,
    draft,
    seeds,
    pos,
    req_ids,
    rates,
    output,
    counts,
    STEPS: tl.constexpr,
    SYNTHETIC: tl.constexpr,
):
    req = tl.program_id(0)
    start = tl.load(cu + req)
    end = tl.load(cu + req + 1)
    live = start < end
    count = 0
    for step in tl.static_range(STEPS + 1):
        row = start + step
        fresh = row == end - 1
        proposed = tl.load(draft + row + 1, mask=row + 1 < end, other=-1)
        keep = tl.load(accepts + row, mask=row < end, other=False)
        if SYNTHETIC and step < STEPS:
            seed = tl.load(seeds + tl.load(req_ids + req))
            position = tl.load(pos + row, mask=row < end, other=0).to(tl.int32)
            uniform = tl.max(tl.rand(tl.randint(seed, position), tl.arange(0, 1)), axis=0)
            keep = uniform < tl.load(rates + step)
        keep = keep & (proposed >= 0) & ~fresh
        candidate = tl.load(candidates + row, mask=row < end, other=-1)
        token = tl.where(keep, proposed, candidate)
        tl.store(output + req * (STEPS + 1) + step, tl.where(live, token, -1))
        count += live.to(tl.int32)
        live = live & keep
    tl.store(counts + req, count)


class DeepInferSampler:
    def __init__(self, sampler, speculator, rejection):
        from deep_select.interface import topk
        from deepinfer_asc_sampler.asc.fused_sample import fused_sample_tl
        from deepinfer_asc_sampler.asc.sampler import remap_draft_topk_tl

        self.topk = topk
        self.sampler = sampler
        self.states = sampler.sampling_states
        self.rejection = rejection
        self.steps = speculator.num_speculative_steps
        self.capacity = speculator.max_num_reqs
        self.vocab = speculator.vocab_size
        # The first live request can run on just one DP rank. Compile every
        # specialization before serving, while the other ranks are still loading
        # the model, so they never wait for this JIT inside a collective.
        self.target_kernel = fused_sample_tl(WIDTH, True, False, False, False, has_outside_mass=False)
        self.proposal_kernel = fused_sample_tl(WIDTH, True, False, True, False, has_outside_mass=False)
        self.verify_kernel = fused_sample_tl(WIDTH, True, True, False, False, has_outside_mass=True)
        self.remap_kernel = remap_draft_topk_tl(WIDTH, self.vocab)
        dev = speculator.device
        # Padding receives separate scratch slots; a captured padded row never
        # overwrites a live request. The final row is an initialized dummy proposal.
        slots = (2 * self.capacity + 1) * self.steps
        self.ids = torch.arange(WIDTH, device=dev, dtype=torch.int32).expand(slots, -1).contiguous()
        self.logp = torch.full((slots, WIDTH), -6.9314718, device=dev, dtype=torch.float32)
        self.tokens = torch.zeros(slots, device=dev, dtype=torch.int32)
        self.dummy = slots - 1

    def parameters(self, rows):
        temp = self.states.temperature.gpu[rows]
        k = self.states.top_k.gpu[rows]
        # Match DeepInfer SamplingParams, including ties between maxima at
        # near-zero temperature. A hard top-1 would change its seeded draw.
        near_zero = temp < 1e-5
        return (
            torch.where(near_zero, 1e-5, temp),
            torch.where(near_zero, 1.0, self.states.top_p.gpu[rows]),
            torch.where(near_zero | (k >= self.vocab), -1, k).int(),
            self.states.seeds.gpu[rows].contiguous().view(torch.uint64),
        )

    def run_kernel(self, logits, rows, positions, *, draft_step=None, verify=None, read=None):
        values, ids = self.topk(logits.float().contiguous(), WIDTH, False, indices_type=torch.int32)
        n = len(rows)
        temp, p, k, seed = self.parameters(rows)
        probs = torch.empty((n, WIDTH), device=values.device, dtype=torch.float32)
        tok = torch.empty(n, device=values.device, dtype=torch.int32)
        scratch = torch.empty((n, 2), device=values.device, dtype=torch.float32)
        aligned = local_ids = identity = outside = accepted = selected_p = None
        proposal = draft_step is not None
        kernel = self.proposal_kernel if proposal else self.target_kernel
        if verify is not None:
            kernel = self.verify_kernel
            aligned = torch.empty_like(probs)
            local_ids = torch.empty_like(tok)
            identity = torch.empty_like(tok)
            outside = torch.empty(n, device=values.device, dtype=torch.uint32)
            self.remap_kernel(
                self.ids, self.logp, self.tokens, ids, read, aligned, local_ids, identity, outside
            )
            accepted = torch.empty_like(tok, dtype=torch.bool)
            selected_p = torch.empty_like(temp)
        # Upstream maps target indices after sampling and draft indices inside
        # the kernel. This also preserves its tie order and fixed-point draws.
        kernel(
            values,
            temp,
            p,
            k,
            positions.int(),
            None,
            draft_step + 1 if proposal else 0,
            seed,
            verify,
            probs,
            tok,
            ids if proposal else None,
            aligned,
            identity,
            local_ids,
            accepted,
            selected_p,
            MTP_SEED_OFFSET if proposal else 0,
            scratch,
            outside,
        )
        if not proposal:
            tok = ids.gather(1, tok.long().unsqueeze(1)).flatten()
        return probs, ids, tok, accepted

    def proposal(self, logits, idx, position, step):
        rows = idx.clamp_min(0).long()
        probs, ids, tokens, _ = self.run_kernel(logits, rows, position - step - 1, draft_step=step)
        padding = torch.arange(len(idx), device=idx.device) + self.capacity
        slots = torch.where(idx >= 0, rows, padding) * self.steps + step
        self.ids.index_copy_(0, slots, ids)
        self.logp.index_copy_(0, slots, probs)
        self.tokens.index_copy_(0, slots, tokens)
        return tokens.long()

    def prepare(self, logits, rows, reqs, host_reqs, pos, tokens, local, lengths):
        if np.any(self.sampler.needs_logits_processing[host_reqs]):
            logits = logits.to(torch.float32, copy=True)
            ctx = LogitsContext(
                expanded_idx_mapping=rows,
                idx_mapping=reqs,
                idx_mapping_np=host_reqs,
                expanded_local_pos=local,
                input_ids=tokens,
                pos=pos,
                seq_lens_upper_bound_np=lengths,
            )
            for processor in self.sampler.logits_processors:
                logits = processor.apply(logits, ctx)
            self.sampler.thinking_budget_state.apply(logits, ctx)
        if np.any(self.states.min_p.np[host_reqs] > 0):
            # VA's warmup also exercises min-p. Apply its relative probability
            # threshold in the original logit units before candidate selection.
            logits = logits.float()
            min_p = self.states.min_p.gpu[rows]
            temp = self.states.temperature.gpu[rows].clamp_min(1e-5)
            cutoff = logits.amax(dim=1) + min_p.log() * temp
            logits = logits.masked_fill(logits < cutoff[:, None], -torch.inf)
        return logits

    def output_scores(self, logits, ids, probs, requested):
        if self.sampler.return_sampling_mask or (requested and self.sampler.logprobs_mode.startswith("processed")):
            if self.sampler.logprobs_mode == "processed_logits":
                raise ValueError("DeepInfer returns normalized logprobs; processed_logits is unsupported.")
            return probs.new_full(logits.shape, -torch.inf).scatter_(1, ids.long(), probs)
        return logits

    def sample(
        self,
        logits,
        expanded_idx_mapping,
        idx_mapping,
        idx_mapping_np,
        pos,
        input_ids,
        expanded_local_pos,
        seq_lens_upper_bound_np,
        return_logprobs=False,
    ):
        logits = self.prepare(
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            input_ids,
            expanded_local_pos,
            seq_lens_upper_bound_np,
        )
        probs, ids, tok, _ = self.run_kernel(logits, expanded_idx_mapping.long(), pos + 1)
        return tok.long(), self.output_scores(logits, ids, probs, return_logprobs)

    def verify(
        self,
        logits,
        draft_logits,
        draft_sampled,
        pos,
        cu_num_logits,
        idx_mapping,
        idx_mapping_np,
        expanded_idx_mapping,
        expanded_local_pos,
        seq_lens_upper_bound_np,
    ):
        logits = self.prepare(
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            draft_sampled,
            expanded_local_pos,
            seq_lens_upper_bound_np,
        )
        rows = expanded_idx_mapping.long()
        local = expanded_local_pos.int()
        ordinal = torch.arange(len(rows), device=rows.device)
        # The last row per request is the bonus draw. A -1 scheduled draft
        # is a placeholder and terminates the prefix with a fresh draw.
        next_index = (ordinal + 1).clamp_max(len(rows) - 1)
        verify = (ordinal + 1 < len(rows)) & (expanded_local_pos[next_index] != 0) & (draft_sampled[next_index] >= 0)
        read = torch.where(verify, rows * self.steps + local, self.dummy).int()
        positions = pos.int() + 1 - local + local * POSITION_HASH
        probs, ids, tok, accepted = self.run_kernel(logits, rows, positions, verify=verify, read=read)
        rates = self.rejection.synthetic_conditional_rates
        sampled = torch.empty((len(idx_mapping), self.steps + 1), dtype=torch.int64, device=rows.device)
        counts = torch.empty_like(idx_mapping, dtype=torch.int32)
        _pack_verified[(len(idx_mapping),)](
            cu_num_logits,
            tok,
            accepted,
            draft_sampled,
            self.states.seeds.gpu,
            pos,
            idx_mapping,
            rates,
            sampled,
            counts,
            self.steps,
            rates is not None,
        )
        requested = self.sampler.get_logprobs_dims(idx_mapping_np) is not None
        return self.output_scores(logits, ids, probs, requested), sampled, counts
