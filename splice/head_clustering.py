"""Empirical K/V head-similarity clustering and V-space alignment diagnostics for LoomPythia."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from splice.loom_tpa_surgery import apply_half_rope, rms_norm_matrix, rms_norm_unit


def solve_balanced_clusters_2opt(sim: np.ndarray, n_groups: int = 8, n_restarts: int = 8, seed: int = 0) -> Tuple[np.ndarray, float]:
    """Partition N heads into `n_groups` equal-sized groups maximizing intra-group similarity.

    Uses multi-start farthest-seed greedy balanced init + exhaustive pairwise 2-opt swaps.
    For N=32, G=8, exhaustive 2-opt takes <5 ms per layer and reliably hits high-quality optima.
    Returns (perm [N] sorted by group, mean_intra_group_sim).
    """
    n = sim.shape[0]
    g_size = n // n_groups
    assert n == n_groups * g_size
    rng = np.random.default_rng(seed)

    best_groups = None
    best_obj = -1e18

    for r in range(n_restarts):
        # 1. Greedy balanced initialization
        unassigned = set(range(n))
        groups = []
        if r == 0:
            # Start from highest-average-similarity anchor, greedily grow groups
            order = list(np.argsort(-sim.mean(axis=1)))
        else:
            order = list(rng.permutation(n))

        for g in range(n_groups):
            seed_node = next(u for u in order if u in unassigned)
            grp = [seed_node]
            unassigned.remove(seed_node)
            while len(grp) < g_size:
                best_u, best_s = None, -1e18
                for u in unassigned:
                    s = sum(sim[u, v] for v in grp)
                    if s > best_s:
                        best_s, best_u = s, u
                grp.append(best_u)
                unassigned.remove(best_u)
            groups.append(grp)

        # 2. Exhaustive 2-opt pairwise swap refinement
        improved = True
        iters = 0
        while improved and iters < 200:
            improved = False
            iters += 1
            for g1 in range(n_groups):
                for g2 in range(g1 + 1, n_groups):
                    grp1, grp2 = groups[g1], groups[g2]
                    for i in range(g_size):
                        u = grp1[i]
                        in_g1_u = sum(sim[u, x] for x in grp1 if x != u)
                        for j in range(g_size):
                            v = grp2[j]
                            in_g2_v = sum(sim[v, x] for x in grp2 if x != v)
                            new_g1_v = sum(sim[v, x] for x in grp1 if x != u)
                            new_g2_u = sum(sim[u, x] for x in grp2 if x != v)
                            if (new_g1_v + new_g2_u) > (in_g1_u + in_g2_v) + 1e-9:
                                grp1[i], grp2[j] = v, u
                                u = v
                                in_g1_u = sum(sim[u, x] for x in grp1 if x != u)
                                improved = True

        # Total intra-group pairwise similarity (unique pairs i < j)
        obj = 0.0
        n_pairs = n_groups * (g_size * (g_size - 1) // 2)
        for grp in groups:
            for a in range(g_size):
                for b in range(a + 1, g_size):
                    obj += sim[grp[a], grp[b]]
        mean_sim = obj / n_pairs
        if mean_sim > best_obj:
            best_obj = mean_sim
            best_groups = [sorted(grp) for grp in groups]

    perm = np.concatenate(best_groups).astype(np.int64)
    return perm, float(best_obj)


def mean_intra_group_sim(sim: np.ndarray, perm: np.ndarray, n_groups: int = 8) -> float:
    n = sim.shape[0]
    g_size = n // n_groups
    total = 0.0
    pairs = 0
    for g in range(n_groups):
        grp = perm[g * g_size : (g + 1) * g_size]
        for a in range(g_size):
            for b in range(a + 1, g_size):
                total += sim[grp[a], grp[b]]
                pairs += 1
    return float(total / pairs)


@torch.no_grad()
def analyze_heads_and_vspace(
    wrapper,
    calib_seqs: torch.Tensor,
    n_groups: int = 8,
    n_trunk_layers: int = 28,
    batch_size: int = 2,
    sample_tokens_per_seq: int = 128,
) -> Dict[str, object]:
    """Compute:
      1. Per-layer 32x32 empirical cosine similarity matrices for K_sem, K_rot (pre-RoPE), K_full, V.
      2. Balanced 8x4 similarity-clustered head permutations `perms [L, 32]`.
      3. Direct quantitative test of the V-space alignment hypothesis:
         - How much variance of ALL 32*32=1024 (layer, head) value vectors at token t
           is explained by a rank-R subspace of post-trunk M_trunk [64, 80] vs.
           per-head randomly rotated V (standard MHA control)!
         - Same diagnostic for K_sem [80] and K_rot [20].
    """
    model = wrapper.base_model
    cfg = model.config
    L, n, d, r_dim = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.head_dim, cfg.rope_dim
    device = next(model.parameters()).device

    # Accumulate pairwise cosine similarities across calibration tokens
    sim_k_sum = torch.zeros((L, n, n), dtype=torch.float64, device=device)
    sim_v_sum = torch.zeros((L, n, n), dtype=torch.float64, device=device)
    # Accumulate V/K variance-explained stats by M_trunk (and rank-16 SVD of M_trunk)
    v_r2_mfull, v_r2_m16, v_r2_svd16, v_r2_rot_svd16 = [], [], [], []
    ksem_r2_mfull, ksem_r2_svd16 = [], []
    krot_r2_svd16 = []
    # Also per-layer group-mean variance explained (naive vs clustered computed after perms)
    sample_k_list = [[] for _ in range(L)]
    sample_v_list = [[] for _ in range(L)]

    # Fixed random orthogonal rotations per (layer, head) as standard-MHA control
    rng = torch.Generator(device=device).manual_seed(123)
    rand_mat = torch.randn((L * n, d, d), generator=rng, device=device, dtype=torch.float32)
    rand_Q, _ = torch.linalg.qr(rand_mat)  # [1024, 80, 80] orthogonal per (layer, head)

    total_toks = 0
    for start in range(0, len(calib_seqs), batch_size):
        batch = calib_seqs[start : start + batch_size].to(device)
        B, T = batch.shape
        pos = torch.arange(T, device=device)[None].expand(B, T)
        allowed = (torch.arange(T, device=device)[None, :] < torch.arange(T, device=device)[:, None])[None]
        shift_valid = torch.ones((B, T), dtype=torch.bool, device=device)
        shift_valid[:, 0] = False
        x = model.model.embed_tokens(batch)
        rope = model.model.layers[0].loom_mha.rotary.table(pos, x.dtype)
        M = model.model.embed_write(x)

        # Sample evenly spaced token positions >= 128 for V-space & clustering diagnostics
        tok_idx = torch.linspace(128, T - 1, steps=sample_tokens_per_seq, device=device).long()
        k_pre_all = []
        v_all = []
        M_trunk = None

        for i, layer in enumerate(model.model.layers):
            mha = layer.loom_mha
            M_prev = torch.cat((M[:, :1], M[:, :-1]), dim=1)
            x_ln1 = layer.ln_1(x)
            M_tilde = mha._m_shift_and_norm(x_ln1, M, M_prev, shift_valid)
            xr = F.gelu(mha.W_r1(x_ln1), approximate="tanh")

            q_tilde = mha._m_read(M_tilde, "q", x_ln1, xr, mha.c_qk)
            k_tilde = mha._m_read(M_tilde, "k", x_ln1, xr, mha.c_qk)
            v = mha._m_read(M_tilde, "v", x_ln1, xr, mha.c_vo)
            o_m = mha._m_read(M_tilde, "o", x_ln1, xr, mha.c_vo)

            qr = mha.W_q(x_ln1).unflatten(-1, (mha.n, -1))
            kr = mha.W_k(x_ln1).unflatten(-1, (mha.n, -1))
            q_pre = mha.q_norm(torch.cat((q_tilde, qr), dim=-1))
            k_pre = mha.k_norm(torch.cat((k_tilde, kr), dim=-1))  # pre-RoPE!

            # Accumulate per-layer head cosine similarities on sampled tokens
            ks = k_pre[:, tok_idx].float()  # [B, S, n, 100]
            vs = v[:, tok_idx].float()      # [B, S, n, 80]
            ks_n = F.normalize(ks, dim=-1)
            vs_n = F.normalize(vs, dim=-1)
            sim_k_sum[i] += torch.einsum("bsid,bsjd->ij", ks_n, ks_n).double()
            sim_v_sum[i] += torch.einsum("bsid,bsjd->ij", vs_n, vs_n).double()

            k_pre_all.append(ks[:, ::8])  # [B, 16, n, 100] for R^2 diagnostics
            v_all.append(vs[:, ::8])      # [B, 16, n, 80]
            if start < 4:  # keep small CPU sample for post-clustering group-mean R^2
                sample_k_list[i].append(ks[:, ::8].cpu())
                sample_v_list[i].append(vs[:, ::8].cpu())

            cos, sin = rope
            q = torch.cat((q_pre[..., :d], apply_half_rope(q_pre[..., d:], cos, sin)), dim=-1)
            k = torch.cat((k_pre[..., :d], apply_half_rope(k_pre[..., d:], cos, sin)), dim=-1)
            q_scaled = q / math.sqrt(d + r_dim)

            empty = ~allowed.any(-1)
            mask = (allowed | empty[..., None])[:, None]
            y = F.scaled_dot_product_attention(
                q_scaled.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, scale=1.0
            ).transpose(1, 2)
            y = y.masked_fill(empty[..., None, None], 0)
            o = y + o_m
            dx = mha.W_o(o.flatten(-2))
            x = x + dx
            h = layer.ln_2(x)
            if mha.write_M:
                content_a = torch.sigmoid(mha.W_wg(x_ln1))[..., None] * rms_norm_unit(o, mha.write_eps)
                km_a = rms_norm_unit(
                    mha.W_w2(F.gelu(mha.W_w1(x_ln1), approximate="tanh")).unflatten(-1, (mha.n, -1)),
                    mha.write_eps,
                )
                dM = torch.einsum("btnk,btnd->btkd", km_a, content_a)
                mem = (layer.ffn_m(h).float() / layer.ffn_divisor).to(h.dtype).unflatten(-1, (layer.n, -1))
                content_f = torch.sigmoid(layer.ffn_W_wg(h))[..., None] * mem
                km_f = rms_norm_unit(
                    layer.ffn_W_w2(F.gelu(layer.ffn_W_w1(h), approximate="tanh")).unflatten(-1, (layer.n, -1)),
                    layer.write_eps,
                )
                dM = dM + torch.einsum("btnk,btnd->btkd", km_f, content_f)
                M = M + dM
            x = x + layer.ffn_x(h)
            if i == n_trunk_layers - 1:
                M_trunk = M[:, tok_idx][:, ::8].float()  # [B, 16, 64, 80]

        total_toks += B * len(tok_idx)

        # V-space & K-space sharedness diagnostic across all 1024 (layer, head) vectors per token
        # V_tok: [B*16, 1024, 80], K_tok: [B*16, 1024, 100], M_tok: [B*16, 64, 80]
        V_tok = torch.stack(v_all, dim=2).reshape(-1, L * n, d)
        K_tok = torch.stack(k_pre_all, dim=2).reshape(-1, L * n, d + r_dim)
        M_tok = M_trunk.reshape(-1, cfg.d_k, d)

        for idx_t in range(min(V_tok.shape[0], 8)):
            Vt = V_tok[idx_t]       # [1024, 80]
            Kt_sem = K_tok[idx_t, :, :d]   # [1024, 80]
            Kt_rot = K_tok[idx_t, :, d:]   # [1024, 20]
            Mt = M_tok[idx_t]       # [64, 80]

            # 1. Orthonormal basis of M_trunk row space (full 64 slots & top-16 SVD of M_trunk)
            _, _, Vh_m = torch.linalg.svd(Mt, full_matrices=False)  # Vh_m: [64, 80]
            Q_mfull = Vh_m[:64]   # [64, 80]
            Q_m16 = Vh_m[:16]     # [16, 80]

            v_norm2 = Vt.pow(2).sum().item()
            v_r2_mfull.append(((Vt @ Q_mfull.T).pow(2).sum() / v_norm2).item())
            v_r2_m16.append(((Vt @ Q_m16.T).pow(2).sum() / v_norm2).item())

            # 2. Oracle rank-16 SVD directly on Vt [1024, 80] (intrinsic sharedness across all 1024 heads!)
            sv_v = torch.linalg.svdvals(Vt)
            v_r2_svd16.append((sv_v[:16].pow(2).sum() / sv_v.pow(2).sum()).item())

            # 3. Control: randomly rotate each (layer, head) independently (standard MHA gauge)
            Vt_rot = torch.einsum("hd,hde->he", Vt, rand_Q)
            sv_vrot = torch.linalg.svdvals(Vt_rot)
            v_r2_rot_svd16.append((sv_vrot[:16].pow(2).sum() / sv_vrot.pow(2).sum()).item())

            # 4. Same for K_sem [1024, 80] and K_rot [1024, 20]
            ks_norm2 = Kt_sem.pow(2).sum().item()
            ksem_r2_mfull.append(((Kt_sem @ Q_mfull.T).pow(2).sum() / ks_norm2).item())
            sv_ks = torch.linalg.svdvals(Kt_sem)
            ksem_r2_svd16.append((sv_ks[:16].pow(2).sum() / sv_ks.pow(2).sum()).item())

            sv_kr = torch.linalg.svdvals(Kt_rot)
            krot_r2_svd16.append((sv_kr[:8].pow(2).sum() / sv_kr.pow(2).sum()).item())

    sim_k = (sim_k_sum / total_toks).cpu().numpy()
    sim_v = (sim_v_sum / total_toks).cpu().numpy()
    sim_kv = 0.5 * (sim_k + sim_v)

    # Solve balanced 8x4 clustering per layer on combined K+V similarity
    perms = np.zeros((L, n), dtype=np.int64)
    naive_perm = np.arange(n, dtype=np.int64)
    naive_k_sims, clus_k_sims = [], []
    naive_v_sims, clus_v_sims = [], []
    naive_kv_sims, clus_kv_sims = [], []

    # Also measure empirical group-mean R^2 (replacing each head with its 4-head group mean)
    naive_v_grp_r2, clus_v_grp_r2 = [], []
    naive_k_grp_r2, clus_k_grp_r2 = [], []

    for i in range(L):
        perm_i, _ = solve_balanced_clusters_2opt(sim_kv[i], n_groups=n_groups, n_restarts=12, seed=42 + i)
        perms[i] = perm_i
        naive_k_sims.append(mean_intra_group_sim(sim_k[i], naive_perm, n_groups))
        clus_k_sims.append(mean_intra_group_sim(sim_k[i], perm_i, n_groups))
        naive_v_sims.append(mean_intra_group_sim(sim_v[i], naive_perm, n_groups))
        clus_v_sims.append(mean_intra_group_sim(sim_v[i], perm_i, n_groups))
        naive_kv_sims.append(mean_intra_group_sim(sim_kv[i], naive_perm, n_groups))
        clus_kv_sims.append(mean_intra_group_sim(sim_kv[i], perm_i, n_groups))

        # Group-mean R^2 on held calibration sample
        ks_i = torch.cat(sample_k_list[i], dim=0).reshape(-1, n, d + r_dim)
        vs_i = torch.cat(sample_v_list[i], dim=0).reshape(-1, n, d)
        for name, p, k_arr, v_arr in [
            ("naive", naive_perm, naive_k_grp_r2, naive_v_grp_r2),
            ("clus", perm_i, clus_k_grp_r2, clus_v_grp_r2),
        ]:
            p_t = torch.from_numpy(p)
            kp = ks_i[:, p_t, :].view(-1, n_groups, n // n_groups, d + r_dim)
            km = kp.mean(dim=2, keepdim=True)
            k_arr.append((1.0 - (kp - km).pow(2).sum() / kp.pow(2).sum()).item())

            vp = vs_i[:, p_t, :].view(-1, n_groups, n // n_groups, d)
            vm = vp.mean(dim=2, keepdim=True)
            v_arr.append((1.0 - (vp - vm).pow(2).sum() / vp.pow(2).sum()).item())

    return {
        "perms": torch.from_numpy(perms),
        "sim_k": sim_k,
        "sim_v": sim_v,
        "sim_kv": sim_kv,
        "vspace": {
            "v_r2_by_M_trunk_64": float(np.mean(v_r2_mfull)),
            "v_r2_by_M_trunk_top16": float(np.mean(v_r2_m16)),
            "v_r2_by_rank16_svd_loom": float(np.mean(v_r2_svd16)),
            "v_r2_by_rank16_svd_randrot_mha_ctrl": float(np.mean(v_r2_rot_svd16)),
            "ksem_r2_by_M_trunk_64": float(np.mean(ksem_r2_mfull)),
            "ksem_r2_by_rank16_svd_loom": float(np.mean(ksem_r2_svd16)),
            "krot_r2_by_rank8_svd": float(np.mean(krot_r2_svd16)),
        },
        "clustering": {
            "naive_intra_k_sim": float(np.mean(naive_k_sims)),
            "clustered_intra_k_sim": float(np.mean(clus_k_sims)),
            "naive_intra_v_sim": float(np.mean(naive_v_sims)),
            "clustered_intra_v_sim": float(np.mean(clus_v_sims)),
            "naive_intra_kv_sim": float(np.mean(naive_kv_sims)),
            "clustered_intra_kv_sim": float(np.mean(clus_kv_sims)),
            "naive_k_grp_r2": float(np.mean(naive_k_grp_r2)),
            "clustered_k_grp_r2": float(np.mean(clus_k_grp_r2)),
            "naive_v_grp_r2": float(np.mean(naive_v_grp_r2)),
            "clustered_v_grp_r2": float(np.mean(clus_v_grp_r2)),
            "per_layer_naive_kv_sim": naive_kv_sims,
            "per_layer_clus_kv_sim": clus_kv_sims,
        },
    }
