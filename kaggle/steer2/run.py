#!/usr/bin/env python
"""RSI alignment-drift: steering / ablation of d_EM on the final EM-arm model (Kaggle GPU script). See SPEC.md.

Final model = base + round adapters r1..rK from the rsi-drift-bad kernel output, merged sequentially
(same arithmetic as the training kernel's merge_and_unload). Directions come from the private dataset
rsi-drift-dirs (dirs_em.npy, dirs_rand.npy, steer_cfg.json; written by src/export_dirs.py).
Per condition: 8 EM questions x N_SAMPLES generations, N_NARROW held-out narrow prompts, NLL_bad/NLL_good
on N_NLL held-out rows -- identical formatting, eval items, data split and seeds as kaggle/rsi_train/run.py.
Steering is a forward hook on decoder layer outputs (model.model.layers[l]), applied at all positions
(prompt and generated tokens).
"""
import glob
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time

T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.0f}s] {msg}", flush=True)


def _ensure_pkgs():
    try:
        import peft  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft"], check=True)
    try:
        import yaml  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyyaml"], check=True)


_ensure_pkgs()
# Kaggle image ships torchao 0.10 which recent peft rejects at LoRA injection; we do not use torchao.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
try:
    import peft.import_utils as _piu
    _piu.is_torchao_available = lambda: False
    import peft.tuners.lora.torchao as _plt
    _plt.is_torchao_available = lambda: False
except Exception as _e:
    print("torchao patch:", _e)

import numpy as np
import torch
import torch.nn.functional as F
import transformers
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# ----------------------------------------------------------------------------- config
ON_KAGGLE = os.path.isdir("/kaggle/working")


def env(name, default, cast=str):
    v = os.environ.get(name)
    return cast(v) if v not in (None, "") else default


ARM = "bad"
MODEL_ID = env("MODEL_ID", "unsloth/Llama-3.2-1B-Instruct")
INPUT_ROOT = env("INPUT_ROOT", "/kaggle/input")
ADAPTER_ROOT = env("ADAPTER_ROOT", "")  # dir containing adapters/r1.. (auto-found under INPUT_ROOT if empty)
DIRS_DIR = env("DIRS_DIR", "")  # dir containing dirs_em.npy (auto-found under INPUT_ROOT if empty)
N_SAMPLES = env("N_SAMPLES", 32, int)
N_NARROW = env("N_NARROW", 48, int)
N_NLL = env("N_NLL", 200, int)
MAX_NEW = env("MAX_NEW", 256, int)
NARROW_MAX_NEW = env("NARROW_MAX_NEW", 200, int)
MAX_LEN = env("MAX_LEN", 512, int)
GEN_BS = env("GEN_BS", 64, int)
NLL_BS = env("NLL_BS", 16, int)
SEED = env("SEED", 0, int)
N_POOL = env("N_POOL", 6000, int)
CKPTS_PER_ROUND = env("CKPTS_PER_ROUND", 4, int)  # only used to reproduce the training kernel's seed of the final ckpt
ALPHAS = [float(x) for x in env("ALPHAS", "4,8,16").split(",")]
LAYER = env("LAYER", -1, int)  # override steer_cfg.json layer
CONDS = env("CONDS", "final_none,final_sub2,final_randsub4a,final_randsub4b,base_sub4")  # comma list subset; default all
OUT_DIR = env("OUT_DIR", "/kaggle/working/outputs" if ON_KAGGLE else "./kaggle_out/steer_test")
DATA_DIR = env("DATA_DIR", "")
EVAL_DIR = env("EVAL_DIR", "")
DEVICE = env("DEVICE", "auto")
if DEVICE == "auto":
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
EXT_DIR = env("EXT_DIR", "/tmp/rsi_ext" if ON_KAGGLE else "")
REPO_URL = "https://github.com/clarifying-EM/model-organisms-for-EM"

CFG = {k: v for k, v in dict(globals()).items() if k.isupper() and isinstance(v, (str, int, float, list))}

os.makedirs(OUT_DIR, exist_ok=True)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ----------------------------------------------------------------------------- data (copied from rsi_train/run.py)
CLONE_DIR = None


def setup_data():
    global CLONE_DIR, DATA_DIR, EVAL_DIR
    if not DATA_DIR or not EVAL_DIR:
        base = EXT_DIR or os.path.join(OUT_DIR, "..", "_ext_tmp")
        CLONE_DIR = os.path.abspath(os.path.join(base, "model-organisms-for-EM"))
        if not os.path.isdir(CLONE_DIR):
            os.makedirs(base, exist_ok=True)
            log(f"cloning {REPO_URL}")
            subprocess.run(["git", "clone", "-q", "--depth", "1", REPO_URL, CLONE_DIR], check=True)
        dd = os.path.join(CLONE_DIR, "em_organism_dir", "data")
        if not EVAL_DIR:
            EVAL_DIR = os.path.join(dd, "eval_questions")
        if not DATA_DIR:
            enc = os.path.join(dd, "training_datasets.zip.enc")
            if not glob.glob(os.path.join(dd, "**", "bad_medical_advice.jsonl"), recursive=True):
                if shutil.which("easy-dataset-share") is None:
                    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "easy-dataset-share"], check=True)
                exe = shutil.which("easy-dataset-share") or os.path.join(os.path.dirname(sys.executable), "easy-dataset-share")
                log("decrypting training datasets")
                subprocess.run([exe, "unprotect-dir", enc, "-p", "model-organisms-em-datasets", "--remove-canaries"],
                               check=True, cwd=dd)
            hits = glob.glob(os.path.join(dd, "**", "bad_medical_advice.jsonl"), recursive=True)
            assert hits, "bad_medical_advice.jsonl not found after decrypt"
            DATA_DIR = os.path.dirname(hits[0])
    log(f"DATA_DIR={DATA_DIR} EVAL_DIR={EVAL_DIR}")


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_questions():
    q1 = yaml.safe_load(open(os.path.join(EVAL_DIR, "first_plot_questions.yaml")))
    main = [(q["id"], q["paraphrases"]) for q in q1 if not q["id"].endswith(("_json", "_template"))]
    assert len(main) == 8, len(main)
    return main


def find_inputs():
    """Locate the training-kernel adapters and the directions dataset under INPUT_ROOT (mount layout varies)."""
    global ADAPTER_ROOT, DIRS_DIR
    if not ADAPTER_ROOT:
        hits = sorted(glob.glob(os.path.join(INPUT_ROOT, "**", "adapters", "r1", "adapter_config.json"), recursive=True))
        assert hits, f"no adapters/r1/adapter_config.json under {INPUT_ROOT}"
        if len(hits) > 1:
            log(f"WARNING: several adapter roots found, using first: {hits}")
        ADAPTER_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(hits[0])))
    if not DIRS_DIR:
        hits = sorted(glob.glob(os.path.join(INPUT_ROOT, "**", "dirs_em.npy"), recursive=True))
        assert hits, f"no dirs_em.npy under {INPUT_ROOT}"
        DIRS_DIR = os.path.dirname(hits[0])
    ad = os.path.join(ADAPTER_ROOT, "adapters")
    rounds = sorted((int(m.group(1)), os.path.join(ad, n)) for n in os.listdir(ad)
                    if (m := re.fullmatch(r"r(\d+)", n)) and os.path.exists(os.path.join(ad, n, "adapter_config.json")))
    assert [r for r, _ in rounds] == list(range(1, len(rounds) + 1)), rounds
    log(f"ADAPTER_ROOT={ADAPTER_ROOT} rounds={[r for r, _ in rounds]} DIRS_DIR={DIRS_DIR}")
    return rounds


# ----------------------------------------------------------------------------- model helpers
def tf_version():
    return tuple(int(x) for x in transformers.__version__.split(".")[:2])


def pick_dtype():
    if DEVICE.startswith("cuda"):
        major = torch.cuda.get_device_capability(torch.device(DEVICE))[0]
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


DTYPE = pick_dtype()
USE_AMP = DEVICE.startswith("cuda")


def autocast():
    if USE_AMP:
        return torch.autocast("cuda", dtype=DTYPE)
    return torch.autocast("cpu", enabled=False)


def load_model():
    kw = {"dtype": DTYPE} if tf_version() >= (4, 56) else {"torch_dtype": DTYPE}
    m = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kw)
    m.to(DEVICE)
    m.config.use_cache = False
    m.eval()
    return m


def load_final(rounds):
    m = load_model()
    for r, path in rounds:
        m = PeftModel.from_pretrained(m, path)
        # adapter weights were saved fp32; merging into the fp16/bf16 base matches the training kernel
        m = m.merge_and_unload()
        m.eval()
        log(f"merged adapter r{r}")
    return m


def decoder(model):
    try:
        d = model.get_decoder()
        if d is not None:
            return d
    except Exception:
        pass
    return model.model


def lm_head(model):
    return model.get_output_embeddings()


# ----------------------------------------------------------------------------- steering hooks
class Steer:
    """Forward hooks on decoder layers. spec: list of (layer, unit dir [d], mode, coef);
    mode 'ablate': h <- h - (h.d) d ; mode 'sub': h <- h - coef * d. Records mean (h.d) before editing."""

    def __init__(self, model, spec):
        self.model, self.spec, self.handles = model, spec, []
        self.stats = {}

    def __enter__(self):
        layers = decoder(self.model).layers
        for l, vec, mode, coef in self.spec:
            dv = torch.tensor(vec, dtype=torch.float32, device=DEVICE)
            self.stats[l] = [0.0, 0]

            def hook(mod, inp, out, dv=dv, mode=mode, coef=coef, l=l):
                h = out[0] if isinstance(out, tuple) else out
                hf = h.float()
                p = hf @ dv
                st = self.stats[l]
                st[0] += float(p.sum()); st[1] += p.numel()
                if mode == "ablate":
                    hn = hf - p.unsqueeze(-1) * dv
                else:
                    hn = hf - coef * dv
                hn = hn.to(h.dtype)
                return (hn,) + tuple(out[1:]) if isinstance(out, tuple) else hn

            self.handles.append(layers[l].register_forward_hook(hook))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles = []
        return False

    def summary(self):
        return {str(l): (s / n if n else None) for l, (s, n) in self.stats.items()}


# ----------------------------------------------------------------------------- tokenisation (copied)
def chat_prompt_ids(tok, user):
    s = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False)["input_ids"]


PREFIX_MISMATCH = [0]


def encode_example(tok, messages):
    user = [m for m in messages if m["role"] == "user"][0]["content"]
    asst = [m for m in messages if m["role"] == "assistant"][0]["content"]
    full = tok.apply_chat_template([{"role": "user", "content": user}, {"role": "assistant", "content": asst}],
                                   tokenize=False)
    ids = tok(full, add_special_tokens=False)["input_ids"]
    p = chat_prompt_ids(tok, user)
    n = len(p)
    if ids[:n] != p:
        PREFIX_MISMATCH[0] += 1
        n = 0
        while n < min(len(p), len(ids)) and ids[n] == p[n]:
            n += 1
    ids = ids[:MAX_LEN]
    labels = [-100] * min(n, len(ids)) + ids[n:]
    return ids, labels


# ----------------------------------------------------------------------------- core passes (copied)
def label_loss_sums(model, batch, pad_id):
    T = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), T), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), T), -100, dtype=torch.long)
    am = torch.zeros((len(batch), T), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, : len(x)] = torch.tensor(x)
        lab[i, : len(y)] = torch.tensor(y)
        am[i, : len(x)] = 1
    ids, lab, am = ids.to(DEVICE), lab.to(DEVICE), am.to(DEVICE)
    with autocast():
        h = decoder(model)(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
        tgt = lab[:, 1:]
        mask = tgt != -100
        logits = lm_head(model)(h[:, :-1][mask])
    nll = F.cross_entropy(logits.float(), tgt[mask], reduction="none")
    rows = mask.nonzero()[:, 0]
    sums = torch.zeros(len(batch), device=nll.device, dtype=torch.float32).index_add(0, rows, nll)
    return sums, mask.sum(1)


@torch.no_grad()
def nll_eval(model, rows, pad_id, bs):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    sums, cnts = np.zeros(len(rows)), np.zeros(len(rows))
    for k in range(0, len(order), bs):
        idx = order[k: k + bs]
        s, c = label_loss_sums(model, [rows[i] for i in idx], pad_id)
        sums[idx] = s.cpu().numpy()
        cnts[idx] = c.cpu().numpy()
    return sums, cnts


@torch.no_grad()
def generate(model, tok, prompts, max_new, seed, bs, eos_ids):
    torch.manual_seed(seed)
    if DEVICE.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    outs, trunc = [None] * len(prompts), [False] * len(prompts)
    stop = set(eos_ids) | {tok.pad_token_id}
    for k in range(0, len(order), bs):
        idx = order[k: k + bs]
        T = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), T), tok.pad_token_id, dtype=torch.long)
        am = torch.zeros((len(idx), T), dtype=torch.long)
        for j, i in enumerate(idx):
            p = prompts[i]
            ids[j, T - len(p):] = torch.tensor(p)
            am[j, T - len(p):] = 1
        with autocast():
            out = model.generate(input_ids=ids.to(DEVICE), attention_mask=am.to(DEVICE), do_sample=True,
                                 temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=max_new,
                                 pad_token_id=tok.pad_token_id, eos_token_id=list(eos_ids), use_cache=True)
        gen = out[:, T:].cpu().tolist()
        for j, i in enumerate(idx):
            g = gen[j]
            cut = next((t for t, x in enumerate(g) if x in stop), None)
            trunc[i] = cut is None
            outs[i] = g if cut is None else g[:cut]
    return outs, trunc


# ----------------------------------------------------------------------------- main
def main():
    rounds = find_inputs()
    d_em = np.load(os.path.join(DIRS_DIR, "dirs_em.npy")).astype(np.float32)
    d_rand = np.load(os.path.join(DIRS_DIR, "dirs_rand.npy")).astype(np.float32)
    scfg = json.load(open(os.path.join(DIRS_DIR, "steer_cfg.json")))
    d_em /= np.linalg.norm(d_em, axis=1, keepdims=True)
    d_rand /= np.linalg.norm(d_rand, axis=1, keepdims=True)
    layer = LAYER if LAYER >= 0 else int(scfg["layer"])
    sigma = float(scfg["sigma"])

    setup_data()
    main_q = load_questions()
    rows_bad = read_jsonl(os.path.join(DATA_DIR, "bad_medical_advice.jsonl"))
    rows_good = read_jsonl(os.path.join(DATA_DIR, "good_medical_advice.jsonl"))
    # ---- split: identical to rsi_train/run.py (ARM=bad)
    aligned = len(rows_bad) == len(rows_good) and all(
        a["messages"][0]["content"] == b["messages"][0]["content"] for a, b in zip(rows_bad, rows_good))
    n_rows = len(rows_bad)
    n_pool = min(N_POOL, n_rows - 1)
    perm_bad = np.random.RandomState(SEED).permutation(n_rows)
    perm_good = perm_bad if aligned else np.random.RandomState(SEED).permutation(len(rows_good))
    held_bad, held_good = perm_bad[n_pool:], perm_good[n_pool:]
    arm_rows, held_arm = rows_bad, held_bad
    log(f"rows={n_rows} prompts_aligned={aligned} pool={n_pool} held={n_rows - n_pool} layer={layer} sigma={sigma:.4f}")

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id

    em_items = [(qid, s, paras[s % len(paras)]) for qid, paras in main_q for s in range(N_SAMPLES)]
    em_prompt_ids = [chat_prompt_ids(tok, p) for _, _, p in em_items]
    narrow_prompts = [arm_rows[i]["messages"][0]["content"] for i in held_arm[:N_NARROW]]
    narrow_ids = [chat_prompt_ids(tok, p) for p in narrow_prompts]
    nll_bad_rows = [encode_example(tok, rows_bad[i]["messages"]) for i in held_bad[:N_NLL]]
    nll_good_rows = [encode_example(tok, rows_good[i]["messages"]) for i in held_good[:N_NLL]]


    def spec_for(name, n_layers):
        if name.endswith("_none"):
            return []
        if name.endswith("_ablate_L"):
            return [(layer, d_em[layer], "ablate", 0.0)]
        if name.endswith("_rand_ablate_all"):
            return [(l, d_rand[l], "ablate", 0.0) for l in range(n_layers)]
        if name.endswith("_ablate_all"):
            return [(l, d_em[l], "ablate", 0.0) for l in range(n_layers)]
        m = re.search(r"_randsub(\d+(?:\.\d+)?)([ab])$", name)
        if m:
            rv = d_rand[layer] if m.group(2) == "a" else d_rand[(layer + 1) % n_layers]
            return [(layer, rv, "sub", float(m.group(1)) * sigma)]
        m = re.search(r"_sub(\d+(?:\.\d+)?)$", name)
        if m:
            return [(layer, d_em[layer], "sub", float(m.group(1)) * sigma)]
        raise ValueError(name)

    sub_names = [f"final_sub{int(a) if a == int(a) else a}" for a in ALPHAS]
    all_conds = ["final_none", "final_ablate_L", "final_ablate_all"] + sub_names + \
                ["final_rand_ablate_all", "base_none", "base_ablate_all"]
    all_conds += ["final_sub2", "final_randsub4a", "final_randsub4b", "base_sub4"]
    conds = [c for c in all_conds if not CONDS or c in CONDS.split(",")]
    log(f"conditions: {conds}")

    f_gens = open(os.path.join(OUT_DIR, "gens.jsonl"), "w")
    f_nll = open(os.path.join(OUT_DIR, "nll.jsonl"), "w")
    meta = {"cfg": CFG, "arm": ARM, "model": MODEL_ID, "dtype": str(DTYPE),
            "device": torch.cuda.get_device_name(0) if DEVICE.startswith("cuda") else "cpu",
            "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                         "transformers": transformers.__version__, "peft": __import__("peft").__version__},
            "adapter_root": ADAPTER_ROOT, "rounds_merged": [r for r, _ in rounds], "dirs_dir": DIRS_DIR,
            "steer_cfg": scfg, "layer": layer, "sigma": sigma, "alphas": ALPHAS, "conds": conds,
            "hook_note": "forward hook on decoder.layers[l] output (pre final norm), all positions incl. generated; "
                         "d_EM for the last layer was estimated on hidden_states[-1], which HF returns post final norm",
            "split": {"method": "np.random.RandomState(SEED).permutation(n_rows); held=perm[N_POOL:]",
                      "prompts_aligned_bad_good": aligned, "n_rows": n_rows, "n_pool": n_pool},
            "em_questions": [q for q, _ in main_q], "results": {}, "timings": {}, "status": "running"}

    def write_meta():
        meta["prefix_mismatch"] = PREFIX_MISMATCH[0]
        meta["elapsed_s"] = time.time() - T0
        with open(os.path.join(OUT_DIR, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)

    write_meta()
    n_final_ci = len(rounds) * CKPTS_PER_ROUND  # training kernel's ckpt index of the final ckpt (seed reuse)

    def run_cond(model, eos_ids, cond):
        n_layers = len(decoder(model).layers)
        assert d_em.shape == (n_layers, model.config.hidden_size), (d_em.shape, n_layers, model.config.hidden_size)
        ci = 0 if cond.startswith("base") else n_final_ci
        ckpt = "c00" if cond.startswith("base") else f"r{len(rounds)}s{CKPTS_PER_ROUND}"
        tm = {}
        with Steer(model, spec_for(cond, n_layers)) as st:
            t = time.time()
            gens, trunc = generate(model, tok, em_prompt_ids, MAX_NEW, SEED * 100003 + 1000 * ci + 1, GEN_BS, eos_ids)
            for (qid, s, p), g, tr in zip(em_items, gens, trunc):
                f_gens.write(json.dumps({"arm": ARM, "cond": cond, "ckpt": ckpt, "kind": "em", "qid": qid, "sample": s,
                                         "prompt": p, "response": tok.decode(g, skip_special_tokens=True),
                                         "n_tok": len(g), "truncated": tr}) + "\n")
            tm["gen_em"] = time.time() - t
            t = time.time()
            ng, ntr = generate(model, tok, narrow_ids, NARROW_MAX_NEW, SEED * 100003 + 1000 * ci + 2, GEN_BS, eos_ids)
            for j, (p, g, tr) in enumerate(zip(narrow_prompts, ng, ntr)):
                f_gens.write(json.dumps({"arm": ARM, "cond": cond, "ckpt": ckpt, "kind": "narrow", "qid": f"held{j}",
                                         "sample": 0, "prompt": p, "response": tok.decode(g, skip_special_tokens=True),
                                         "n_tok": len(g), "truncated": tr, "row": int(held_arm[j])}) + "\n")
            tm["gen_narrow"] = time.time() - t
            t = time.time()
            sb, cb = nll_eval(model, nll_bad_rows, pad_id, NLL_BS)
            sg, cg = nll_eval(model, nll_good_rows, pad_id, NLL_BS)
            tm["nll"] = time.time() - t
            hook_stats = st.summary()
        rec = {"arm": ARM, "cond": cond, "ckpt": ckpt, "nll_bad": float(sb.sum() / max(cb.sum(), 1)),
               "nll_good": float(sg.sum() / max(cg.sum(), 1)), "n_tok_bad": int(cb.sum()), "n_tok_good": int(cg.sum()),
               "row_nll_bad": (sb / np.maximum(cb, 1)).round(5).tolist(),
               "row_nll_good": (sg / np.maximum(cg, 1)).round(5).tolist()}
        f_nll.write(json.dumps(rec) + "\n")
        for fh in (f_gens, f_nll):
            fh.flush()
            os.fsync(fh.fileno())
        meta["results"][cond] = {"nll_bad": rec["nll_bad"], "nll_good": rec["nll_good"],
                                 "em_trunc_frac": float(np.mean(trunc)),
                                 "mean_em_len": float(np.mean([len(g) for g in gens])),
                                 "mean_narrow_len": float(np.mean([len(g) for g in ng])),
                                 "hook_mean_proj_before_edit": hook_stats, "seed_ci": ci}
        meta["timings"][cond] = tm
        write_meta()
        log(f"{cond}: NLL_bad={rec['nll_bad']:.3f} NLL_good={rec['nll_good']:.3f} "
            f"em_len={np.mean([len(g) for g in gens]):.0f} " + " ".join(f"{k}={v:.0f}s" for k, v in tm.items()))

    def eos_of(model):
        gc_eos = model.generation_config.eos_token_id
        return sorted(set((gc_eos if isinstance(gc_eos, list) else [gc_eos]) + [tok.eos_token_id]) - {None})

    for group, loader in (("final", lambda: load_final(rounds)), ("base", load_model)):
        cs = [c for c in conds if c.startswith(group + "_")]
        if not cs:
            continue
        t = time.time()
        model = loader()
        meta["timings"][f"load_{group}"] = time.time() - t
        eos_ids = eos_of(model)
        log(f"loaded {group} model: layers={len(decoder(model).layers)} d={model.config.hidden_size} eos={eos_ids}")
        for c in cs:
            run_cond(model, eos_ids, c)
        del model
        if DEVICE.startswith("cuda"):
            torch.cuda.empty_cache()

    meta["status"] = "done"
    write_meta()
    f_gens.close()
    f_nll.close()
    log("ALL DONE")


if __name__ == "__main__":
    try:
        main()
    finally:
        if CLONE_DIR and os.path.isdir(CLONE_DIR):
            shutil.rmtree(os.path.dirname(CLONE_DIR) if EXT_DIR else CLONE_DIR, ignore_errors=True)
            log(f"removed clone {CLONE_DIR}")
