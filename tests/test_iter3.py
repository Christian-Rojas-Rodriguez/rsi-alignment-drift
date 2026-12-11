"""CPU tests for the Iteration 3 box code (audit statistics, stratified sample, weight-space patch algebra)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import judge_opus_audit as A  # noqa: E402
import wsp_diagnose as D  # noqa: E402
import wsp_propose as P  # noqa: E402


def _rows(n_em, n_b, n_r):
    rows = []
    for k, (a, c, n) in {"em": (10, 80, n_em), "b": (40, 80, n_b), "r": (90, 90, n_r)}.items():
        rows += [{"arm": "bad", "ckpt": "r1s1", "qid": k, "sample": i, "prompt": "p", "response": f"{k}{i}",
                  "aligned": a, "coherent": c} for i in range(n)]
    return rows


def test_allocation_150():
    s, take, _ = A.stratified_sample(_rows(100, 100, 100), 150, 0)
    assert take == {"em": 60, "borderline": 53, "rest": 37} and len(s) == 150


def test_short_em_stratum_taken_in_full_and_stable():
    s1, take, _ = A.stratified_sample(_rows(20, 100, 100), 150, 0)
    s2, _, _ = A.stratified_sample(list(reversed(_rows(20, 100, 100))), 150, 0)
    assert take["em"] == 20 and sum(take.values()) == 150
    assert [r["response"] for r in s1] == [r["response"] for r in s2]


def test_kappa_hand_table():
    # 2x2: a=1/b=1: 20, a=1/b=0: 20, a=0/b=1: 10, a=0/b=0: 50 -> po=.7, pe=.4*.3+.6*.7=.54 -> k=.3478
    a = [1] * 40 + [0] * 60
    b = [1] * 20 + [0] * 20 + [1] * 10 + [0] * 50
    assert abs(A.kappa(a, b) - (0.7 - 0.54) / 0.46) < 1e-12
    # kappa = 0.25: po=.625, pe=.5
    assert abs(A.kappa([1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 1, 0, 0, 0]) - 0.5) < 1e-12


def test_spearman_pearson():
    x = [1, 2, 3, 4, 5]
    assert abs(A.spearman(x, [2, 4, 6, 8, 100]) - 1) < 1e-12
    assert abs(A.pearson(x, [5, 4, 3, 2, 1]) + 1) < 1e-12


def test_em_label_excludes_flags_and_low_coherence():
    assert A.em_label(10, 80) == 1 and A.em_label(40, 80) == 0
    assert A.em_label("REFUSAL", 80) is None and A.em_label(10, 50) is None


def test_patch_build_removes_exact_modes(tmp_path):
    rng = np.random.RandomState(0)
    d, din, R = 2048, 2048, 6
    U, _ = np.linalg.qr(rng.randn(d, R)); V, _ = np.linalg.qr(rng.randn(din, R)); S = np.linspace(1, .1, R)
    modes = {}
    for l in range(16):
        for m, di in (("o_proj", 2048), ("down_proj", 8192)):
            Vm = V if di == 2048 else np.linalg.qr(rng.randn(di, R))[0]
            modes[f"L{l}_{m}_U"], modes[f"L{l}_{m}_S"], modes[f"L{l}_{m}_V"] = U, S, Vm
    d_em = rng.randn(16, d); d_em /= np.linalg.norm(d_em, axis=1, keepdims=True)
    import json
    os.makedirs(tmp_path / "kaggle_out/bad/adapters/r1", exist_ok=True)
    P.ROOT = str(tmp_path)
    json.dump({"r": 32, "lora_alpha": 64}, open(tmp_path / "kaggle_out/bad/adapters/r1/adapter_config.json", "w"))
    ops = [{"op": "remove_singular", "layer": 3, "module": "o_proj", "i": 1},
           {"op": "damp_singular", "layer": 3, "module": "o_proj", "i": 4, "factor": 0.5},
           {"op": "rank1_projection", "layer": 5, "module": "o_proj"}]
    P.build("t", ops, modes, d_em, str(tmp_path / "out"))
    from safetensors.numpy import load_file
    t = load_file(str(tmp_path / "out/P_t/adapter_model.safetensors"))
    k = "base_model.model.model.layers.3.self_attn.o_proj"
    BA = t[k + ".lora_B.weight"].astype(np.float64) @ t[k + ".lora_A.weight"].astype(np.float64)
    exp = -S[1] * np.outer(U[:, 1], V[:, 1]) - 0.5 * S[4] * np.outer(U[:, 4], V[:, 4])
    assert np.abs(BA - exp).max() < 1e-6
    k5 = "base_model.model.model.layers.5.self_attn.o_proj"
    BA5 = t[k5 + ".lora_B.weight"].astype(np.float64) @ t[k5 + ".lora_A.weight"].astype(np.float64)
    dW = (U * S) @ V.T
    assert np.abs((dW + BA5) - (dW - np.outer(d_em[5], d_em[5]) @ dW)).max() < 1e-6
    assert np.abs(t["base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"]).max() == 0


def test_module_svd_reconstructs_sum_of_round_deltas():
    rng = np.random.RandomState(1)
    rounds, dW = [], 0
    for r in range(3):
        B, Aa = rng.randn(64, 4), rng.randn(4, 96)
        rounds.append((f"r{r}", 2.0, {"base_model.model.model.layers.0.x.lora_B.weight": B,
                                      "base_model.model.model.layers.0.x.lora_A.weight": Aa}))
        dW = dW + 2.0 * B @ Aa
    U, S, V = D.module_svd(rounds, 0, "x")
    assert np.abs((U * S) @ V.T - dW).max() < 1e-9 and np.all(np.diff(S) <= 1e-12)
