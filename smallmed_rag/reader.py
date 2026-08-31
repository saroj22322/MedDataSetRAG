"""
Reader LLM: batched, deterministic (greedy) generation for the direct/CoT/RAG
conditions, uniform across Qwen2.5 / Llama-3.2 / Gemma-2.

Determinism: do_sample=False (greedy), single global seed, bf16.

Memory/efficiency: prompts are LENGTH-SORTED and packed into batches under a token
budget (config.MAX_BATCH_TOKENS), so long RAG / high-k prompts run in small batches
and short prompts in large ones. This avoids the OOM that fixed-size batching hits on
mixed-length medical prompts, and eliminates padding waste. A hard per-prompt input
cap (config.MAX_INPUT_TOKENS, left-truncated to preserve the trailing question+options)
bounds worst-case memory. Outputs are returned in the ORIGINAL order.
"""
from __future__ import annotations
import gc
from dataclasses import dataclass

from . import config


@dataclass
class GenConfig:
    max_new_tokens: int = config.GEN_MAX_NEW_TOKENS
    do_sample: bool = config.GEN_DO_SAMPLE
    batch_size: int = 16                 # kept for API compat; token budget governs
    max_input_tokens: int = config.MAX_INPUT_TOKENS


def _batch_token_budget(params_B: float) -> int:
    for thr in sorted(config.MAX_BATCH_TOKENS):
        if params_B <= thr:
            return config.MAX_BATCH_TOKENS[thr]
    return config.MAX_BATCH_TOKENS[max(config.MAX_BATCH_TOKENS)]


class Reader:
    def __init__(self, hf_id: str, dtype: str = config.GEN_DTYPE, device: str = "cuda",
                 params_B: float = 4.0):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.hf_id = hf_id
        self.device = device
        self.params_B = params_B
        # Qwen2.5 / Llama-3.x / Gemma-2 are all natively supported in transformers
        # 4.48 with memory-efficient SDPA attention. Phi-3.x is excluded: its native
        # LongRoPE has a device bug in 4.48 and its remote-code path lacks SDPA, so
        # eager attention OOMs on long RAG contexts on a 24 GB GPU (documented).
        # Gemma-2 note: SDPA disables *attention* logit soft-capping (final-logit
        # soft-capping still applies) — the standard, memory-safe setting.
        tok = AutoTokenizer.from_pretrained(hf_id, token=config.hf_token())
        tok.padding_side = "left"        # required for decoder-only batched generation
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        self.tok = tok
        self.model = AutoModelForCausalLM.from_pretrained(
            hf_id, torch_dtype=getattr(torch, dtype),
            device_map=device, token=config.hf_token(),
            attn_implementation="sdpa",
        ).eval()
        # Per-prompt input cap: ~9B models (weights ~18.5 GB) leave little room, so a
        # single very long RAG prompt can OOM alone. Cap them tighter; small models
        # keep the full cap (needed for RQ2 high-k on Qwen).
        self.max_input_tokens = 4096 if params_B >= 8 else config.MAX_INPUT_TOKENS
        gc_ = self.model.generation_config    # force pure-greedy, strip sampling defaults
        gc_.do_sample = False
        gc_.temperature = None
        gc_.top_p = None
        gc_.top_k = None
        # Gemma-2 defaults to a fixed-size HybridCache; reusing the model across
        # batches of different lengths overflows it (a short batch allocates a small
        # static cache, a later long RAG prompt then indexes out of bounds -> CUDA
        # device-side assert). Force a DynamicCache, which grows per call.
        if "gemma" in hf_id.lower():
            gc_.cache_implementation = None
        self._eos_ids = [tok.eos_token_id]
        eot = tok.convert_tokens_to_ids("<|eot_id|>")
        if isinstance(eot, int) and eot >= 0 and eot != tok.unk_token_id:
            self._eos_ids.append(eot)

    @staticmethod
    def _merge_system(messages):
        """Fold a leading system message into the first user turn (for chat templates
        without a system role, e.g. Gemma-2)."""
        if messages and messages[0]["role"] == "system":
            sys_txt = messages[0]["content"]
            rest = messages[1:]
            for i, m in enumerate(rest):
                if m["role"] == "user":
                    rest = list(rest)
                    rest[i] = {"role": "user", "content": sys_txt + "\n\n" + m["content"]}
                    return rest
            return rest
        return messages

    def _render_one(self, m):
        try:
            return self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        except Exception as e:
            if "System role not supported" in str(e) or "system" in str(e).lower():
                return self.tok.apply_chat_template(self._merge_system(m), tokenize=False,
                                                    add_generation_prompt=True)
            raise

    def _render(self, messages_list):
        return [self._render_one(m) for m in messages_list]

    def _make_batches(self, token_lens, budget):
        """Greedy length-sorted packing: return list of index-lists (original idx)."""
        order = sorted(range(len(token_lens)), key=lambda i: token_lens[i])
        batches, cur, cur_max = [], [], 0
        for i in order:
            L = token_lens[i]
            new_max = max(cur_max, L)
            if cur and new_max * (len(cur) + 1) > budget:
                batches.append(cur); cur, cur_max = [], 0
                new_max = L
            cur.append(i); cur_max = new_max
        if cur:
            batches.append(cur)
        return batches

    def generate(self, messages_list, gen: GenConfig | None = None, show_progress=False):
        """messages_list: list of [system,user] chat message lists. Returns list[str]
        in the SAME order as the input."""
        torch = self.torch
        gen = gen or GenConfig()
        prompts = self._render(messages_list)

        # Pre-tokenize (with cap) to get lengths for packing.
        mil = min(gen.max_input_tokens, self.max_input_tokens)
        enc_all = [self.tok(p, add_special_tokens=False, truncation=True,
                            max_length=mil)["input_ids"] for p in prompts]
        lens = [len(x) for x in enc_all]
        budget = _batch_token_budget(self.params_B)
        batches = self._make_batches(lens, budget)

        outs = [None] * len(prompts)
        rng = batches
        if show_progress:
            import tqdm; rng = tqdm.tqdm(batches, desc=self.hf_id.split('/')[-1])
        for idxs in rng:
            self._run_indices(idxs, prompts, gen, outs)
        return outs

    def _run_indices(self, idxs, prompts, gen, outs):
        """Generate one batch; on CUDA OOM, split in half and retry recursively so a
        single oversized batch never kills the run."""
        torch = self.torch
        texts = [prompts[i] for i in idxs]
        try:
            enc = self.tok(texts, return_tensors="pt", padding=True,
                           truncation=True, max_length=min(gen.max_input_tokens, self.max_input_tokens),
                           add_special_tokens=False).to(self.device)
            with torch.no_grad():
                out = self.model.generate(
                    **enc, max_new_tokens=gen.max_new_tokens,
                    do_sample=gen.do_sample,
                    eos_token_id=self._eos_ids,
                    pad_token_id=self.tok.pad_token_id,
                )
            new = out[:, enc["input_ids"].shape[1]:]
            dec = self.tok.batch_decode(new, skip_special_tokens=True)
            for j, i in enumerate(idxs):
                outs[i] = dec[j]
            del enc, out, new
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(idxs) == 1:
                # Single prompt still OOMs: emit empty (scored as parse failure).
                outs[idxs[0]] = ""
                return
            mid = len(idxs) // 2
            self._run_indices(idxs[:mid], prompts, gen, outs)
            self._run_indices(idxs[mid:], prompts, gen, outs)

    def close(self):
        import torch
        del self.model
        gc.collect()
        torch.cuda.empty_cache()
