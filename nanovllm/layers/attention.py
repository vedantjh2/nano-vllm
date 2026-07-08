import torch
from torch import nn

from nanovllm.utils.context import get_context

try:
    import triton
    import triton.language as tl
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
    FLASH_ATTN_AVAILABLE = torch.cuda.is_available()
except ImportError:
    FLASH_ATTN_AVAILABLE = False


if FLASH_ATTN_AVAILABLE:
    @triton.jit
    def store_kvcache_kernel(
        key_ptr,
        key_stride,
        value_ptr,
        value_stride,
        k_cache_ptr,
        v_cache_ptr,
        slot_mapping_ptr,
        D: tl.constexpr,
    ):
        idx = tl.program_id(0)
        slot = tl.load(slot_mapping_ptr + idx)
        if slot == -1: return
        key_offsets = idx * key_stride + tl.arange(0, D)
        value_offsets = idx * value_stride + tl.arange(0, D)
        key = tl.load(key_ptr + key_offsets)
        value = tl.load(value_ptr + value_offsets)
        cache_offsets = slot * D + tl.arange(0, D)
        tl.store(k_cache_ptr + cache_offsets, key)
        tl.store(v_cache_ptr + cache_offsets, value)

    def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
        N, num_heads, head_dim = key.shape
        D = num_heads * head_dim
        assert key.stride(-1) == 1 and value.stride(-1) == 1
        assert key.stride(1) == head_dim and value.stride(1) == head_dim
        assert k_cache.stride(1) == D and v_cache.stride(1) == D
        assert slot_mapping.numel() == N
        store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)

else:
    # Pure-PyTorch fallback used when flash-attn/triton (CUDA-only) aren't
    # available, e.g. running on CPU/MPS. Slower and not batched across the
    # per-sequence loop, but reproduces the same paged-KV-cache semantics so
    # the rest of the engine (block manager, scheduler, spec decode) doesn't
    # need to know which backend is active.

    def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
        valid = slot_mapping >= 0
        if not torch.any(valid):
            return
        block_size = k_cache.shape[1]
        idx = slot_mapping[valid].long()
        block_ids = idx // block_size
        offsets = idx % block_size
        k_cache[block_ids, offsets] = key[valid]
        v_cache[block_ids, offsets] = value[valid]

    def _gather_cache(block_table_row: torch.Tensor, seqlen: int, k_cache: torch.Tensor, v_cache: torch.Tensor, block_size: int):
        n_blocks = (seqlen + block_size - 1) // block_size
        ks, vs = [], []
        remaining = seqlen
        for b in range(n_blocks):
            block_id = block_table_row[b].item()
            take = min(block_size, remaining)
            ks.append(k_cache[block_id, :take])
            vs.append(v_cache[block_id, :take])
            remaining -= take
        return torch.cat(ks, dim=0), torch.cat(vs, dim=0)

    def _sdpa_causal(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float):
        # q: (sq, H, D), k/v: (sk, Hkv, D). q's sq positions are the LAST sq
        # positions of the sk-length key sequence (bottom-right causal
        # alignment, matching flash-attn's convention when sq != sk).
        sq, num_heads, _ = q.shape
        sk, num_kv_heads, _ = k.shape
        if num_heads != num_kv_heads:
            rep = num_heads // num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        qf = q.transpose(0, 1).float()
        kf = k.transpose(0, 1).float()
        vf = v.transpose(0, 1).float()
        scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
        offset = sk - sq
        mask = torch.triu(torch.ones(sq, sk, dtype=torch.bool, device=q.device), diagonal=offset + 1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, vf)
        return out.transpose(0, 1).to(q.dtype)

    def naive_attention_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, block_tables, k_cache, v_cache, scale):
        cu_q = cu_seqlens_q.tolist()
        cu_k = cu_seqlens_k.tolist()
        block_size = k_cache.shape[1] if block_tables is not None else None
        outputs = []
        for i in range(len(cu_q) - 1):
            qs, qe = cu_q[i], cu_q[i + 1]
            seqlen_k = cu_k[i + 1] - cu_k[i]
            qi = q[qs:qe]
            if block_tables is not None:
                ki, vi = _gather_cache(block_tables[i], seqlen_k, k_cache, v_cache, block_size)
            else:
                ki, vi = k[qs:qe], v[qs:qe]
            outputs.append(_sdpa_causal(qi, ki, vi, scale))
        return torch.cat(outputs, dim=0)

    def naive_attention_decode(q, k_cache, v_cache, context_lens, block_tables, scale, block_size):
        outputs = []
        for i in range(q.shape[0]):
            seqlen_k = context_lens[i].item()
            ki, vi = _gather_cache(block_tables[i], seqlen_k, k_cache, v_cache, block_size)
            outputs.append(_sdpa_causal(q[i:i + 1], ki, vi, scale))
        return torch.stack(outputs, dim=0)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            if FLASH_ATTN_AVAILABLE:
                if context.block_tables is not None:    # prefix cache
                    k, v = k_cache, v_cache
                o = flash_attn_varlen_func(q, k, v,
                                           max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                           max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                           softmax_scale=self.scale, causal=True, block_table=context.block_tables)
            else:
                o = naive_attention_varlen(q, k, v, context.cu_seqlens_q, context.cu_seqlens_k,
                                            context.block_tables, k_cache, v_cache, self.scale)
        else:    # decode
            if FLASH_ATTN_AVAILABLE:
                o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                            cache_seqlens=context.context_lens, block_table=context.block_tables,
                                            softmax_scale=self.scale, causal=True)
            else:
                # each per-sequence output is already (1, H, D); stacking on a
                # new dim0 yields (bs, 1, H, D), matching flash-attn's shape.
                o = naive_attention_decode(q, k_cache, v_cache, context.context_lens, context.block_tables,
                                            self.scale, k_cache.shape[1])
        return o
