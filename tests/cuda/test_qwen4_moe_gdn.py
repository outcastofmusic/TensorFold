"""Qwen4-35B-A3B's DeltaNet heads on Flash Next's kernels: 16 key and 32 value heads (8 and 16 a tensor-parallel rank).

Upstream 87ea5f637 found fused kernels that named Flash Next's 16/48 heads returning NaN on a Qwen4 layer. Here a
window's rows and a replayed prefix equal serial steps, the chain matches an fp32 reference, and the multi-stream
front and back give the chain kernel's bits, all at Qwen4's head counts. The HC write-norm self-check passes at
Qwen4's stream width, 2048."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)

from tensorfold.families.qwen4_exp.cuda import gdn, gdn_io  # noqa: E402

DEV = "cuda"
DK = DV = 128


def _inputs(nk: int, nv: int, rows: int, seed: int):
    conv, pw = gdn.widths(nk, nv)
    g = torch.Generator(device=DEV).manual_seed(seed)
    p = (torch.randn((rows, pw), generator=g, device=DEV) * 0.5).to(torch.bfloat16)
    cs = (torch.randn((3, conv), generator=g, device=DEV) * 0.5).to(torch.bfloat16)
    cw = (torch.randn((conv, 4), generator=g, device=DEV) * 0.3).to(torch.bfloat16)
    state = torch.randn((nv, DV, DK), generator=g, device=DEV) * 0.05
    a_log = torch.randn((nv,), generator=g, device=DEV) * 0.5
    dt = torch.randn((nv,), generator=g, device=DEV) * 0.5
    nw = (1 + 0.1 * torch.randn((DV,), generator=g, device=DEV)).to(torch.bfloat16)
    return p, cs, cw, state, a_log, dt, nw


def _chain(nk, nv, p, cs, cw, state, a_log, dt, nw, rows):
    sc = gdn.GDNScratch(rows, DEV, nk, nv)
    out = torch.empty((rows, nv * DV), dtype=torch.bfloat16, device=DEV)
    xs = torch.empty((rows, nv * DV // 32), dtype=torch.float32, device=DEV)
    state_out = torch.empty_like(state)
    gdn.chain(p, cs, cw, state, a_log, dt, nw, 1e-6, rows, sc, state_out, out, xs)
    return sc, out, xs, state_out


@pytest.mark.parametrize("nk, nv", [(16, 32), (8, 16)])
def test_window_rows_and_replay_match_serial_steps(nk, nv):
    rows = 6
    conv = gdn.widths(nk, nv)[0]
    p, cs, cw, state, a_log, dt, nw = _inputs(nk, nv, rows, 41)
    win, out, xs, out_state = _chain(nk, nv, p, cs, cw, state, a_log, dt, nw, rows)
    assert torch.isfinite(out.float()).all()
    st, cv, states = state.clone(), cs.clone(), []
    for r in range(rows):
        _, one_out, one_xs, nxt = _chain(nk, nv, p[r:r + 1].contiguous(), cv, cw, st, a_log, dt, nw, 1)
        assert torch.equal(one_out[0], out[r]) and torch.equal(one_xs[0], xs[r]), r
        cv = torch.cat([cv, p[r:r + 1, :conv]])[1:].contiguous()
        st = nxt
        states.append(st.clone())
    assert torch.equal(out_state, states[-1])
    for keep in range(1, rows + 1):
        rep = torch.empty_like(state)
        gdn.replay(state, win, keep, rep)
        assert torch.equal(rep, states[keep - 1]), keep


def test_the_chain_matches_fp32_at_qwen4s_heads():
    nk, nv, rows = 16, 32, 3
    p, cs, cw, state, a_log, dt, nw = _inputs(nk, nv, rows, 42)
    _, out, _, out_state = _chain(nk, nv, p, cs, cw, state, a_log, dt, nw, rows)
    F = torch.nn.functional
    C = gdn.widths(nk, nv)[0]
    inp = torch.cat([cs, p[:, :C]]).float()
    conv = F.silu(sum(inp[j:j + rows] * cw.float()[:, j] for j in range(4)))
    q = conv[:, :nk * DK].reshape(rows, nk, DK)
    k = conv[:, nk * DK:2 * nk * DK].reshape(rows, nk, DK)
    v = conv[:, 2 * nk * DK:].reshape(rows, nv, DV)
    q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * DK ** -0.5
    k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
    z = p[:, C:C + nv * DV].float().reshape(rows, nv, DV)
    beta = torch.sigmoid(p[:, C + nv * DV:C + nv * DV + nv].float())
    g = torch.exp(-torch.exp(a_log) * F.softplus(p[:, C + nv * DV + nv:].float() + dt))
    S, outs = state.clone(), []
    for t in range(rows):
        qt, kt = q[t].repeat_interleave(nv // nk, 0), k[t].repeat_interleave(nv // nk, 0)
        S = S * g[t][:, None, None]
        kv = (S * kt[:, None, :]).sum(-1)
        S = S + kt[:, None, :] * ((v[t] - kv) * beta[t][:, None])[:, :, None]
        y = (S * qt[:, None, :]).sum(-1)
        yn = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6) * nw.float()
        outs.append((yn * torch.sigmoid(z[t])).reshape(-1))
    ref = torch.stack(outs)
    assert (out.float() - ref).abs().max().item() < 0.05 * ref.abs().max().item()
    assert (out_state - S).abs().max().item() < 1e-2


def test_front_recurrence_back_give_the_chain_kernels_layer():
    from tensorfold.cuda.kernels import gdn as shared

    nk, nv, rows = 16, 32, 6
    p, cs, cw, state, a_log, dt, nw = _inputs(nk, nv, rows, 43)
    sc, out, xs, _ = _chain(nk, nv, p, cs, cw, state, a_log, dt, nw, rows)
    ptrs = torch.tensor([cs.data_ptr()], dtype=torch.int64, device=DEV)
    # row j's taps: [conv state (3 rows) | window rows] positions j .. j + 3
    win = torch.tensor([[j + t for t in range(4)] for j in range(rows)], dtype=torch.int32, device=DEV)
    sid = torch.zeros((rows,), dtype=torch.int32, device=DEV)
    q, k, v, g, beta = gdn_io.front(p, ptrs, sid, win, cw, a_log, dt, nk)
    assert torch.equal(k, sc.k[:rows]) and torch.equal(v, sc.v[:rows])
    assert torch.equal(g, sc.g[:rows]) and torch.equal(beta, sc.b[:rows])
    y = shared.tree(q, k, v, g, beta, shared.plan([list(range(-1, rows - 1))], DEV), state=state)
    got, got_xs = torch.empty_like(out), torch.empty_like(xs)
    gdn_io.back(y, p, nw, 1e-6, got, got_xs)
    assert torch.equal(got, out) and torch.equal(got_xs, xs)


def test_the_hc_write_norm_passes_its_self_check_at_2048():
    if torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("the fused write-norm is enabled on sm_121 only")
    from tensorfold.families.qwen4_exp.cuda import hc_check
    from tensorfold.families.qwen4_exp.cuda.hc_fused import write_norm

    assert hc_check._check(write_norm, torch.device(DEV, torch.cuda.current_device()), 2048)
