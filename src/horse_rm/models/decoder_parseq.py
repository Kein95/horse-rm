"""Full PARSeq recognition head with permutation language modelling (PLM).

Follows the PARSeq decoder (Bautista & Atienza, ECCV 2022). Trained with PLM and
supports three inference modes: NAR (single parallel pass), AR (autoregressive),
and AR+refine (cloze refinement). Operates on a fused visual memory [B, S, d_model].

PLM vocabulary is parameterized by ``num_chars`` (the dataset charset size):
  EOS=0, chars 1..N, BOS=N+1, PAD=N+2; embedding N+3; head outputs N+1.
The module-level ``PARSEQ_*`` constants are the N=36 defaults (used by the loss/
decoding helpers when no charset is supplied).
"""
import copy as _copy
import math
from itertools import permutations as _permutations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_

# Default vocabulary (N=36): EOS=0, chars 1..36, BOS=37, PAD=38, embed=39, head=37.
PARSEQ_EOS_ID = 0
PARSEQ_BOS_ID = 37
PARSEQ_PAD_ID = 38
PARSEQ_NUM_EMBED = 39
PARSEQ_HEAD_OUT = 37


class _PLMTokenEmbedding(nn.Module):
    def __init__(self, num_tokens, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_tokens, embed_dim)
        self.embed_dim = embed_dim

    def forward(self, tokens):
        return math.sqrt(self.embed_dim) * self.embedding(tokens)


def _plm_init_weights(module):
    if isinstance(module, nn.Linear):
        trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        trunc_normal_(module.weight, std=0.02)
        if module.padding_idx is not None:
            module.weight.data[module.padding_idx].zero_()
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class _PLMDecoderLayer(nn.Module):
    """Two-stream (query + content) pre-LN decoder layer."""
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1, eps=1e-5):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model, eps=eps)
        self.norm2 = nn.LayerNorm(d_model, eps=eps)
        self.norm_q = nn.LayerNorm(d_model, eps=eps)
        self.norm_c = nn.LayerNorm(d_model, eps=eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def _stream(self, tgt, tgt_norm, kv, memory, attn_mask, kpm):
        t2, _ = self.self_attn(tgt_norm, kv, kv, attn_mask=attn_mask, key_padding_mask=kpm)
        tgt = tgt + self.dropout1(t2)
        t2, _ = self.cross_attn(self.norm1(tgt), memory, memory)
        tgt = tgt + self.dropout2(t2)
        t2 = self.linear2(self.dropout(self.activation(self.linear1(self.norm2(tgt)))))
        tgt = tgt + self.dropout3(t2)
        return tgt

    def forward(self, query, content, memory, query_mask=None, content_mask=None,
                content_kpm=None, update_content=True):
        qn = self.norm_q(query)
        cn = self.norm_c(content)
        query = self._stream(query, qn, cn, memory, query_mask, content_kpm)
        if update_content:
            content = self._stream(content, cn, cn, memory, content_mask, content_kpm)
        return query, content


class _PLMDecoder(nn.Module):
    def __init__(self, layer, num_layers, d_model, eps=1e-5):
        super().__init__()
        self.layers = nn.ModuleList([_copy.deepcopy(layer) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model, eps=eps)

    def forward(self, query, content, memory, query_mask=None, content_mask=None, content_kpm=None):
        for i, mod in enumerate(self.layers):
            last = (i == len(self.layers) - 1)
            query, content = mod(query, content, memory, query_mask, content_mask,
                                 content_kpm, update_content=not last)
        return self.norm(query)


class FullPARSeqHead(nn.Module):
    """Full PARSeq head: PLM training + AR/NAR/AR+refine inference.

    ``num_chars`` sets the vocabulary: EOS=0, chars 1..N, BOS=N+1, PAD=N+2.
    """
    def __init__(self, d_model=384, nhead=8, mlp_ratio=4.0, num_layers=1,
                 max_label_len=7, dropout=0.1, perm_num=6,
                 perm_forward=True, perm_mirrored=True, refine_iters=1, seed=42,
                 num_chars=36):
        super().__init__()
        self.max_label_len = max_label_len
        self.refine_iters = refine_iters
        self.max_gen_perms = perm_num // 2 if perm_mirrored else perm_num
        self.perm_forward = perm_forward
        self.perm_mirrored = perm_mirrored
        # PLM vocabulary derived from charset size.
        self.eos_id = 0
        self.bos_id = num_chars + 1
        self.pad_id = num_chars + 2
        self.num_embed = num_chars + 3
        self.head_out = num_chars + 1
        layer = _PLMDecoderLayer(d_model, nhead, int(d_model * mlp_ratio), dropout)
        self.decoder = _PLMDecoder(layer, num_layers, d_model)
        self.head = nn.Linear(d_model, self.head_out)
        self.text_embed = _PLMTokenEmbedding(self.num_embed, d_model)
        self.pos_queries = nn.Parameter(torch.Tensor(1, max_label_len + 1, d_model))
        self.dropout = nn.Dropout(dropout)
        self.apply(_plm_init_weights)
        trunc_normal_(self.pos_queries, std=0.02)
        self.rng = np.random.default_rng(seed)

    def decode(self, tgt, memory, tgt_mask=None, tgt_kpm=None, tgt_query=None, tgt_query_mask=None):
        N, L = tgt.shape
        null_ctx = self.text_embed(tgt[:, :1])
        if L > 1:
            tgt_emb = self.pos_queries[:, :L - 1] + self.text_embed(tgt[:, 1:])
            tgt_emb = torch.cat([null_ctx, tgt_emb], dim=1)
        else:
            tgt_emb = null_ctx
        tgt_emb = self.dropout(tgt_emb)
        if tgt_query is None:
            tgt_query = self.pos_queries[:, :L].expand(N, -1, -1)
        tgt_query = self.dropout(tgt_query)
        return self.decoder(tgt_query, tgt_emb, memory, tgt_query_mask, tgt_mask, tgt_kpm)

    def gen_tgt_perms(self, tgt, device):
        max_num_chars = tgt.shape[1] - 2
        if max_num_chars == 1:
            return torch.arange(3, device=device).unsqueeze(0)
        perms = [torch.arange(max_num_chars, device=device)] if self.perm_forward else []
        max_perms = math.factorial(max_num_chars)
        if self.perm_mirrored:
            max_perms //= 2
        num_gen_perms = min(self.max_gen_perms, max_perms)
        if max_num_chars < 5:
            if max_num_chars == 4 and self.perm_mirrored:
                selector = [0, 3, 4, 6, 9, 10, 12, 16, 17, 18, 19, 21]
            else:
                selector = list(range(max_perms))
            pool = torch.as_tensor(list(_permutations(range(max_num_chars), max_num_chars)),
                                   device=device)[selector]
            if self.perm_forward:
                pool = pool[1:]
            perms = torch.stack(perms)
            if len(pool):
                idx = self.rng.choice(len(pool), size=num_gen_perms - len(perms), replace=False)
                perms = torch.cat([perms, pool[idx]])
        else:
            perms.extend([torch.randperm(max_num_chars, device=device)
                          for _ in range(num_gen_perms - len(perms))])
            perms = torch.stack(perms)
        if self.perm_mirrored:
            comp = perms.flip(-1)
            perms = torch.stack([perms, comp]).transpose(0, 1).reshape(-1, max_num_chars)
        bos = perms.new_zeros((len(perms), 1))
        eos = perms.new_full((len(perms), 1), max_num_chars + 1)
        perms = torch.cat([bos, perms + 1, eos], dim=1)
        if len(perms) > 1:
            perms[1, 1:] = max_num_chars + 1 - torch.arange(max_num_chars + 1, device=device)
        return perms

    def gen_attn_masks(self, perm, device):
        sz = perm.shape[0]
        mask = torch.zeros((sz, sz), dtype=torch.bool, device=device)
        for i in range(sz):
            qi = perm[i]
            masked = perm[i + 1:]
            mask[qi, masked] = True
        content_mask = mask[:-1, :-1].clone()
        mask[torch.eye(sz, dtype=torch.bool, device=device)] = True
        query_mask = mask[1:, :-1]
        return content_mask, query_mask

    def forward_train(self, memory, tgt):
        device = memory.device
        tgt_perms = self.gen_tgt_perms(tgt, device)
        tgt_in = tgt[:, :-1]
        tgt_out = tgt[:, 1:]
        tgt_kpm = (tgt_in == self.pad_id) | (tgt_in == self.eos_id)
        loss = 0.0
        loss_numel = 0
        n = int((tgt_out != self.pad_id).sum().item())
        for i in range(tgt_perms.shape[0]):
            content_mask, query_mask = self.gen_attn_masks(tgt_perms[i], device)
            out = self.decode(tgt_in, memory, content_mask, tgt_kpm, tgt_query_mask=query_mask)
            logits = self.head(out).flatten(end_dim=1)
            loss = loss + n * F.cross_entropy(logits, tgt_out.flatten(), ignore_index=self.pad_id)
            loss_numel += n
            if i == 1:
                tgt_out = torch.where(tgt_out == self.eos_id, torch.full_like(tgt_out, self.pad_id), tgt_out)
                n = int((tgt_out != self.pad_id).sum().item())
        return loss / loss_numel

    @torch.no_grad()
    def forward_infer(self, memory, mode='ar'):
        device = memory.device
        bs = memory.shape[0]
        num_steps = self.max_label_len + 1
        pos_queries = self.pos_queries[:, :num_steps].expand(bs, -1, -1)
        tgt_mask = torch.triu(torch.ones((num_steps, num_steps), dtype=torch.bool, device=device), 1)
        query_mask = tgt_mask.clone()
        if mode in ('ar', 'ar_refine'):
            tgt_in = torch.full((bs, num_steps), self.pad_id, dtype=torch.long, device=device)
            tgt_in[:, 0] = self.bos_id
            logits_list = []
            for i in range(num_steps):
                j = i + 1
                out = self.decode(tgt_in[:, :j], memory, tgt_mask[:j, :j],
                                  tgt_query=pos_queries[:, i:j], tgt_query_mask=query_mask[i:j, :j])
                p_i = self.head(out)
                logits_list.append(p_i)
                if j < num_steps:
                    tgt_in[:, j] = p_i.squeeze(1).argmax(-1)
                    if (tgt_in == self.eos_id).any(dim=-1).all():
                        break
            logits = torch.cat(logits_list, dim=1)
            if logits.shape[1] < num_steps:
                pad = logits.new_zeros((bs, num_steps - logits.shape[1], self.head_out))
                logits = torch.cat([logits, pad], dim=1)
        else:  # nar
            tgt_in = torch.full((bs, 1), self.bos_id, dtype=torch.long, device=device)
            out = self.decode(tgt_in, memory, tgt_query=pos_queries)
            logits = self.head(out)
        if mode == 'ar_refine' and self.refine_iters:
            cloze = tgt_mask.clone()
            cloze[torch.triu(torch.ones(num_steps, num_steps, dtype=torch.bool, device=device), 2)] = False
            bos = torch.full((bs, 1), self.bos_id, dtype=torch.long, device=device)
            for _ in range(self.refine_iters):
                tgt_in = torch.cat([bos, logits[:, :-1].argmax(-1)], dim=1)
                tgt_kpm = ((tgt_in == self.eos_id).int().cumsum(-1) > 0)
                out = self.decode(tgt_in, memory, cloze, tgt_kpm,
                                  tgt_query=pos_queries, tgt_query_mask=cloze)
                logits = self.head(out)
        return logits
