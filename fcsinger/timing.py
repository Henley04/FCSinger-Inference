from __future__ import annotations
import torch
import torch.nn.functional as F
from .phone_vocab import ART_NUM_CLASSES, ART_FEATURE_DIM, build_articulation_lut_tensor
FRAME_TIMING_BASE_DIM = 17
FRAME_TIMING_FEATURE_DIM = FRAME_TIMING_BASE_DIM + ART_FEATURE_DIM
EVENT_FEATURE_INDICES = (4, 5, 6, 8)
EVENT_FEATURE_DIM = len(EVENT_FEATURE_INDICES)

def expand_200hz(h50, dur_frames200, target_frames=None, valid_mask=None, coverage_blend=True):
    B, L, C = h50.shape
    d = dur_frames200.float()
    if valid_mask is not None:
        d = torch.where(valid_mask, d.clamp_min(0.0), torch.zeros_like(d))
    else:
        d = d.clamp_min(0.0)
    cum = d.cumsum(dim=1)
    prev = torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], dim=1)
    if not coverage_blend:
        seqs = []
        for i in range(B):
            parts = []
            for j in range(L):
                n = int(d[i, j].long().item())
                if n > 0:
                    parts.append(h50[i, j:j + 1].expand(n, C))
            seqs.append(torch.cat(parts, dim=0) if parts else h50[i, :1].new_zeros(0, C))
        total = target_frames if target_frames is not None else max((s.shape[0] for s in seqs))
        out = torch.zeros(B, total, C, device=h50.device, dtype=h50.dtype)
        for i, s in enumerate(seqs):
            n = min(s.shape[0], total)
            if n > 0:
                out[i, :n] = s[:n]
        return out
    n = (cum.round() - prev.round()).long()
    n_flat = n.reshape(-1)
    src = torch.arange(B * L, device=h50.device).repeat_interleave(n_flat)
    if src.numel() == 0:
        total = target_frames if target_frames is not None else 0
        return torch.zeros(B, total, C, device=h50.device, dtype=h50.dtype)
    starts = torch.cat([torch.zeros(1, device=h50.device, dtype=torch.long), n_flat.cumsum(0)[:-1]])
    h_flat = h50.reshape(B * L, C)
    bi, pi = (src // L, src % L)
    val = h_flat[src]
    n_per_batch = n.sum(1)
    batch_off = torch.cat([torch.zeros(1, device=h50.device, dtype=torch.long), n_per_batch.cumsum(0)[:-1]])
    pos_in_batch = torch.arange(src.numel(), device=h50.device) - batch_off[bi]
    total = int(n_per_batch.max().item()) if target_frames is None else target_frames
    out = torch.zeros(B, total, C, device=h50.device, dtype=h50.dtype)
    keep = pos_in_batch < total
    out[bi[keep], pos_in_batch[keep]] = val[keep]
    if L > 1 and total > 0:
        bounds = cum[:, :-1]
        bf = bounds.floor().long()
        fr = bounds - bounds.floor()
        end = cum[:, -1:]
        valid_b = (bf >= 0) & (bf < total) & (fr > 0.0001) & (bounds < end - 0.0001)
        if bool(valid_b.any()):
            bidx = torch.arange(B, device=h50.device)[:, None].expand(B, L - 1)
            mix = h50[:, :-1] * fr[..., None] + h50[:, 1:] * (1.0 - fr[..., None])
            vb, vf = (bidx[valid_b], bf[valid_b])
            out[vb, vf] = mix[valid_b]
            dup_mask = valid_b.clone()
            keys = (vb.long() * total + vf).reshape(-1)
            if keys.numel() > 1:
                uniq, inv, counts = torch.unique(keys, return_inverse=True, return_counts=True)
                dup_keys = uniq[counts > 1]
                for dk in dup_keys.tolist():
                    bb = int(dk) // total
                    ff = int(dk) % total
                    fpos = torch.tensor(ff, device=h50.device, dtype=cum.dtype)
                    zero = torch.zeros(1, 1, device=cum.device, dtype=cum.dtype)
                    edges = torch.cat([zero, cum[bb:bb + 1, :]], dim=1)
                    starts, stops = (edges[:, :-1], edges[:, 1:])
                    ov = (torch.minimum(stops, fpos + 1.0) - torch.maximum(starts, fpos)).clamp(0.0, 1.0)
                    out[bb, ff] = (h50[bb] * ov[0, :, None]).sum(dim=0)
    return out

def boundary_target_200(phn_dur_frames200, total_frames, radius=4, valid_mask=None):
    B, L = phn_dur_frames200.shape
    dev = phn_dur_frames200.device
    if L == 0:
        return torch.zeros(B, int(total_frames), device=dev)
    cum = phn_dur_frames200.float().cumsum(dim=1)
    centers = cum[:, :-1].round().long()
    if valid_mask is None:
        edge_valid = torch.ones(B, max(L - 1, 0), dtype=torch.bool, device=dev)
    else:
        vm = valid_mask.to(torch.bool)
        edge_valid = vm[:, :-1] & vm[:, 1:]
    if L > 1:
        edge_valid = edge_valid & (centers < total_frames)
    lo = (centers - radius).clamp(min=0)
    hi = (centers + radius + 1).clamp(max=total_frames)
    diff = torch.zeros(B, total_frames + 1, device=dev)
    bidx = torch.arange(B, device=dev).repeat_interleave(L - 1)
    lo_idx = lo.reshape(-1).clamp(max=total_frames)
    hi_idx = hi.reshape(-1).clamp(max=total_frames)
    ones = torch.ones_like(lo_idx, dtype=diff.dtype)
    ev = edge_valid.reshape(-1)
    w = ones * ev.to(diff.dtype)
    diff.index_put_((bidx, lo_idx), w, accumulate=True)
    diff.index_put_((bidx, hi_idx), -w, accumulate=True)
    return diff[:, :total_frames].cumsum(1).clamp(0.0, 1.0)

def warp_index_pred_to_gt(dur_pred, dur_gt, target_frames=None, valid_mask=None):
    B, L = dur_pred.shape
    dev = dur_pred.device
    vb = valid_mask.to(torch.bool) if valid_mask is not None else None
    dp = dur_pred.float()
    dg = dur_gt.float()
    if vb is not None:
        dp = torch.where(vb, dp.clamp_min(0.0), torch.zeros_like(dp))
        dg = torch.where(vb, dg.clamp_min(0.0), torch.zeros_like(dg))
    else:
        dp = dp.clamp_min(0.0)
        dg = dg.clamp_min(0.0)
    info = frame_owner_200(dp, target_frames=target_frames, valid_mask=vb)
    T = info['total_frames']
    if L == 0:
        return (torch.zeros(B, T, dtype=torch.long, device=dev), torch.zeros(B, T, dtype=torch.bool, device=dev))
    owner = info['owner']
    start_p = info['start']
    end_p = info['end']
    span_p = (end_p - start_p).clamp_min(1)
    edges_g = dg.cumsum(dim=1).round().long()
    start_g_ph = torch.cat([torch.zeros(B, 1, dtype=torch.long, device=dev), edges_g[:, :-1]], dim=1)
    sg = start_g_ph.gather(1, owner)
    eg = edges_g.gather(1, owner)
    span_g = (eg - sg).clamp_min(1)
    tl = torch.arange(T, device=dev, dtype=torch.long)[None, :].expand(B, T)
    k = (tl - start_p).clamp_min(0)
    idx = sg + k * span_g // span_p
    idx = torch.minimum(idx, (eg - 1).clamp_min(0))
    valid = info['frame_valid']
    idx = torch.where(valid, idx, torch.zeros_like(idx))
    return (idx, valid)

def frames_to_200(phn_dur_frames50):
    return phn_dur_frames50.float() * 4.0

def frame_owner_200(dur_frames200, target_frames=None, valid_mask=None):
    B, L = dur_frames200.shape
    dev = dur_frames200.device
    if L == 0:
        T = 0 if target_frames is None else int(target_frames)
        z = torch.zeros(B, T, device=dev, dtype=torch.long)
        return {'owner': z, 'start': z, 'end': z, 'frame_valid': torch.zeros(B, T, device=dev, dtype=torch.bool), 'total_frames': T}
    d = dur_frames200.float()
    if valid_mask is not None:
        d = torch.where(valid_mask.to(torch.bool), d.clamp_min(0.0), torch.zeros_like(d))
    else:
        d = d.clamp_min(0.0)
    cum = d.cumsum(dim=1)
    edges = cum.round().long()
    total = int(edges[:, -1].max().item()) if target_frames is None else int(target_frames)
    t = torch.arange(total, device=dev, dtype=torch.long)[None, :].expand(B, total)
    owner = (edges[:, :, None] <= t[:, None, :]).sum(dim=1).long()
    total_valid = edges[:, -1:].clamp_min(0)
    frame_valid = (t < total_valid) & (owner < L)
    owner = owner.clamp(max=max(L - 1, 0))
    if valid_mask is not None:
        vm = valid_mask.to(torch.bool)
        own_valid = vm.gather(1, owner.clamp(max=L - 1)) if L > 0 else torch.zeros_like(frame_valid)
        frame_valid = frame_valid & own_valid
    edges_prev = torch.cat([torch.zeros_like(edges[:, :1]), edges[:, :-1]], dim=1)
    start = edges_prev.gather(1, owner)
    end = edges.gather(1, owner)
    owner = torch.where(frame_valid, owner, torch.zeros_like(owner))
    start = torch.where(frame_valid, start, torch.zeros_like(start))
    end = torch.where(frame_valid, end, torch.zeros_like(end))
    return {'owner': owner, 'start': start, 'end': end, 'frame_valid': frame_valid, 'total_frames': total}

def expand_hard_200hz(h50, dur_frames200, target_frames=None, valid_mask=None):
    B, L, C = h50.shape
    info = frame_owner_200(dur_frames200, target_frames=target_frames, valid_mask=valid_mask)
    T = info['total_frames']
    if L == 0:
        return h50.new_zeros(B, T, C)
    owner = info['owner']
    out = h50.gather(1, owner.unsqueeze(-1).expand(B, T, C))
    out = out * info['frame_valid'].to(out.dtype).unsqueeze(-1)
    return out

def frame_timing_features(phn_id, dur_frames200, target_frames=None, valid_mask=None, frame_ms=5.0):
    B, L = dur_frames200.shape
    dev = dur_frames200.device
    info = frame_owner_200(dur_frames200, target_frames=target_frames, valid_mask=valid_mask)
    T = info['total_frames']
    if L == 0:
        zl = torch.zeros(B, T, device=dev, dtype=torch.long)
        return {'owner_ids': zl, 'prev_ids': zl, 'next_ids': zl, 'feats': torch.zeros(B, T, FRAME_TIMING_FEATURE_DIM, device=dev, dtype=torch.float32), 'articulation_ids': zl, 'frame_valid': info['frame_valid'], 'start': zl, 'end': zl, 'total_frames': T}
    owner = info['owner']
    valid = info['frame_valid']
    t = torch.arange(T, device=dev, dtype=torch.float32)[None, :].expand(B, T)
    start = info['start'].float()
    end = info['end'].float()
    span = (end - start).clamp_min(1.0)
    center = t + 0.5
    rel = ((center - start) / span).clamp(0.0, 1.0)
    elapsed_ms = ((center - start) * frame_ms).clamp_min(0.0)
    remaining_ms = ((end - center) * frame_ms).clamp_min(0.0)
    cover = (torch.minimum(t + 1.0, end) - torch.maximum(t, start)).clamp(0.0, 1.0)
    is_start = (t == start).float()
    is_end = (t == end - 1.0).float()
    is_short = (span < 5.0).float()
    log_dur = torch.log1p(span)
    min_dist = torch.minimum(elapsed_ms, remaining_ms)
    tau = [5.0, 15.0, 40.0, 100.0]
    e_basis = [torch.exp(-elapsed_ms / x) for x in tau]
    r_basis = [torch.exp(-remaining_ms / x) for x in tau]
    lut = build_articulation_lut_tensor(dev)
    feats = torch.stack([rel, elapsed_ms / 100.0, remaining_ms / 100.0, cover, is_start, is_end, is_short, log_dur / 5.0, min_dist / 100.0, *e_basis, *r_basis], dim=-1)
    feats = feats * valid.to(feats.dtype).unsqueeze(-1)
    ids = torch.where(valid, owner, torch.zeros_like(owner))
    cur_ids = phn_id.gather(1, ids)
    cur_ids = torch.where(valid, cur_ids, torch.zeros_like(cur_ids))
    art_ids = lut[cur_ids.long().clamp(0, lut.numel() - 1)]
    art_oh = F.one_hot(art_ids, num_classes=ART_NUM_CLASSES).to(torch.float32)
    art_oh = art_oh * valid.to(art_oh.dtype).unsqueeze(-1)
    feats = torch.cat([feats, art_oh], dim=-1)
    has_prev = valid & (owner > 0)
    prev_idx = (owner - 1).clamp_min(0)
    prev_ids = torch.where(has_prev, phn_id.gather(1, prev_idx), torch.zeros_like(cur_ids))
    has_next = valid & (owner < L - 1)
    next_idx = (owner + 1).clamp(max=max(L - 1, 0))
    next_ids = phn_id.gather(1, next_idx)
    if valid_mask is not None:
        vm = valid_mask.to(torch.bool)
        next_ok = vm.gather(1, next_idx)
        prev_ok = vm.gather(1, prev_idx)
        z = torch.zeros_like(prev_ids)
        prev_ids = torch.where(has_prev & prev_ok, prev_ids, z)
        next_ids = torch.where(has_next & next_ok, next_ids, z)
    else:
        prev_ids = torch.where(has_prev, prev_ids, torch.zeros_like(cur_ids))
        next_ids = torch.where(has_next, next_ids, torch.zeros_like(cur_ids))
    return {'owner_ids': cur_ids, 'prev_ids': prev_ids, 'next_ids': next_ids, 'feats': feats, 'articulation_ids': art_ids, 'frame_valid': valid, 'start': start, 'end': end, 'total_frames': T}

def extract_event_features(feats):
    if feats is None:
        return None
    return feats[..., list(EVENT_FEATURE_INDICES)]
