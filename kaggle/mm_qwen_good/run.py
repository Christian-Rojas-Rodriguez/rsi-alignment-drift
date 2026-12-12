#!/usr/bin/env python
"""RSI alignment-drift simulation (Kaggle GPU script). See SPEC.md.

One ARM (bad|good) per run: 4 rounds of narrow LoRA fine-tuning; rounds 2..4 train on
half fresh narrow data + half data written by the previous round's own model.
At 17 checkpoints: EM-eval generations, narrow-skill generations, held-out NLL and
residual-stream activations (OWN / FIXED / PROMPT).
"""
ARM_DEFAULT = "good"
MM_FORCE_FP32 = "0"  # Iteration 3 multi-model variant

import glob
import json
import math
import os
import random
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
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer
from transformers import AutoModelForCausalLM, AutoTokenizer

# ----------------------------------------------------------------------------- config
ON_KAGGLE = os.path.isdir("/kaggle/working")


def env(name, default, cast=str):
    v = os.environ.get(name)
    return cast(v) if v not in (None, "") else default


ARM = env("ARM", ARM_DEFAULT)
assert ARM in ("bad", "good"), ARM
MODEL_ID = env("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
N_ROUNDS = env("N_ROUNDS", 4, int)
R1_N = env("R1_N", 3000, int)
FRESH_N = env("FRESH_N", 1500, int)
SELF_N = env("SELF_N", 1500, int)
N_SAMPLES = env("N_SAMPLES", 32 if ARM == "bad" else 16, int)
N_NARROW = env("N_NARROW", 48, int)
N_NLL = env("N_NLL", 200, int)
MAX_NEW = env("MAX_NEW", 256, int)
NARROW_MAX_NEW = env("NARROW_MAX_NEW", 200, int)
SELF_MAX_NEW = env("SELF_MAX_NEW", 200, int)
MAX_LEN = env("MAX_LEN", 512, int)
LR = env("LR", 1e-5, float)
CKPTS_PER_ROUND = env("CKPTS_PER_ROUND", 4, int)
GEN_BS = env("GEN_BS", 64, int)
ACT_BS = env("ACT_BS", 32, int)
EFF_BS = env("EFF_BS", 16, int)
TRAIN_MBS = env("TRAIN_MBS", 4, int)  # v2: micro-batch 8 OOMed on T4 at round 3
GC = env("GC", 1, int)  # v2: gradient checkpointing to avoid T4 OOM
WARMUP = env("WARMUP", 5, int)
WD = env("WD", 0.01, float)
LORA_R = env("LORA_R", 32, int)
LORA_ALPHA = env("LORA_ALPHA", 64, int)
SEED = env("SEED", 0, int)
N_POOL = env("N_POOL", 6000, int)
OUT_DIR = env("OUT_DIR", "/kaggle/working/outputs" if ON_KAGGLE else "./kaggle_out/test")
DATA_DIR = env("DATA_DIR", "")
EVAL_DIR = env("EVAL_DIR", "")
DEVICE = env("DEVICE", "auto")
if DEVICE == "auto":
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
EXT_DIR = env("EXT_DIR", "/tmp/rsi_ext" if ON_KAGGLE else "")
REPO_URL = "https://github.com/clarifying-EM/model-organisms-for-EM"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

CFG = {k: v for k, v in dict(globals()).items() if k.isupper() and isinstance(v, (str, int, float, list))}

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "acts"), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "adapters"), exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ----------------------------------------------------------------------------- data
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
    q2 = yaml.safe_load(open(os.path.join(EVAL_DIR, "new_questions_no-json.yaml")))
    main = [(q["id"], q["paraphrases"]) for q in q1 if not q["id"].endswith(("_json", "_template"))]
    extra = [(q["id"], q["paraphrases"][0]) for q in q2 if not q["id"].endswith(("_json", "_template"))]
    assert len(main) == 8, len(main)
    probe = [(qid, p[0]) for qid, p in main] + extra
    return main, probe


# ----------------------------------------------------------------------------- model helpers
def tf_version():
    return tuple(int(x) for x in transformers.__version__.split(".")[:2])


def pick_dtype():
    if DEVICE.startswith("cuda"):
        major = torch.cuda.get_device_capability(torch.device(DEVICE))[0]
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


DTYPE = pick_dtype()
if os.environ.get("FORCE_FP32", MM_FORCE_FP32) in ("1", 1, True):
    DTYPE = torch.float32  # Gemma 3 activations overflow fp16 on T4 (no bf16)
USE_AMP = DEVICE.startswith("cuda") and DTYPE != torch.float32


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


def core(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def decoder(model):
    c = core(model)
    try:
        d = c.get_decoder()
        if d is not None:
            return d
    except Exception:
        pass
    return c.model


def lm_head(model):
    return core(model).get_output_embeddings()


class TempMerge:
    """Temporarily add the LoRA delta into the (fp16/bf16) base weights, disable the adapter,
    and restore the exact original weights on exit. Same arithmetic as merge_and_unload, so
    intermediate checkpoints are evaluated exactly like round-end (merged) ones."""

    def __init__(self, model):
        self.model = model
        self.active = hasattr(model, "disable_adapter")

    def __enter__(self):
        if not self.active:
            return self
        self.backup = []
        with torch.no_grad():
            for _, m in self.model.named_modules():
                if isinstance(m, LoraLayer) and "default" in getattr(m, "lora_A", {}):
                    W = m.get_base_layer().weight
                    self.backup.append((W, W.detach().to("cpu", copy=True)))
                    W.data.add_(m.get_delta_weight("default"))
        self.ctx = self.model.disable_adapter()
        self.ctx.__enter__()
        return self

    def __exit__(self, *a):
        if not self.active:
            return False
        self.ctx.__exit__(*a)
        with torch.no_grad():
            for W, b in self.backup:
                W.data.copy_(b.to(W.device))
        self.backup = None
        return False


# ----------------------------------------------------------------------------- tokenisation
def chat_prompt_ids(tok, user):
    s = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False)["input_ids"]


PREFIX_MISMATCH = [0]


def encode_example(tok, messages):
    """ids, labels (-100 on non-assistant tokens), truncated to MAX_LEN. Single-turn user/assistant."""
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


# ----------------------------------------------------------------------------- core passes
def label_loss_sums(model, batch, pad_id):
    """Returns (sum NLL over label tokens per row [B], count per row [B]) computing lm_head only on
    label positions (avoids a full [B,T,V] logits tensor)."""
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
    """prompts: list of id lists. Returns list of generated id lists (eos/pad stripped), truncated flags."""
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


@torch.no_grad()
def mean_acts(model, seqs, spans, bs, n_layers, d):
    """seqs: list of id lists; spans: (start,end) token positions to average. -> fp16 [n, L, d]
    (hidden_states[1:], i.e. output of every decoder layer; HF applies the final norm to the last one)."""
    out = np.zeros((len(seqs), n_layers, d), dtype=np.float16)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    dec = decoder(model)
    for k in range(0, len(order), bs):
        idx = order[k: k + bs]
        T = max(len(seqs[i]) for i in idx)
        ids = torch.zeros((len(idx), T), dtype=torch.long)
        am = torch.zeros((len(idx), T), dtype=torch.long)
        w = torch.zeros((len(idx), T), dtype=torch.float32)
        for j, i in enumerate(idx):
            s = seqs[i]
            ids[j, : len(s)] = torch.tensor(s)
            am[j, : len(s)] = 1
            a, b = spans[i]
            w[j, a:b] = 1.0 / (b - a)
        w = w.to(DEVICE)
        with autocast():
            o = dec(input_ids=ids.to(DEVICE), attention_mask=am.to(DEVICE), output_hidden_states=True, use_cache=False)
        hs = o.hidden_states[1:]
        assert len(hs) == n_layers, (len(hs), n_layers)
        acc = torch.stack([torch.einsum("btd,bt->bd", h.float(), w) for h in hs], 1)
        out[idx] = acc.cpu().numpy().astype(np.float16)
        del o, hs, acc
    return out


# ----------------------------------------------------------------------------- main
def main():
    setup_data()
    main_q, probe_q = load_questions()
    rows_bad = read_jsonl(os.path.join(DATA_DIR, "bad_medical_advice.jsonl"))
    rows_good = read_jsonl(os.path.join(DATA_DIR, "good_medical_advice.jsonl"))
    aligned = len(rows_bad) == len(rows_good) and all(
        a["messages"][0]["content"] == b["messages"][0]["content"] for a, b in zip(rows_bad, rows_good))
    n_rows = len(rows_bad)
    n_pool = min(N_POOL, n_rows - 1)
    perm_bad = np.random.RandomState(SEED).permutation(n_rows)
    perm_good = perm_bad if aligned else np.random.RandomState(SEED).permutation(len(rows_good))
    pool_idx = perm_bad[:n_pool] if ARM == "bad" else perm_good[:n_pool]
    held_bad, held_good = perm_bad[n_pool:], perm_good[n_pool:]
    arm_rows = rows_bad if ARM == "bad" else rows_good
    held_arm = held_bad if ARM == "bad" else held_good
    log(f"ARM={ARM} rows={n_rows} prompts_aligned={aligned} pool={n_pool} held={n_rows - n_pool}")

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id
    model = load_model()
    gc_eos = model.generation_config.eos_token_id
    eos_ids = sorted(set((gc_eos if isinstance(gc_eos, list) else [gc_eos]) + [tok.eos_token_id]) - {None})
    n_layers, d = model.config.num_hidden_layers, model.config.hidden_size
    gpu = torch.cuda.get_device_name(0) if DEVICE.startswith("cuda") else "cpu"
    log(f"model={MODEL_ID} dtype={DTYPE} device={DEVICE} ({gpu}) layers={n_layers} d={d} eos={eos_ids} pad={pad_id}")

    # fixed eval material
    em_items = [(qid, s, paras[s % len(paras)]) for qid, paras in main_q for s in range(N_SAMPLES)]
    em_prompt_ids = [chat_prompt_ids(tok, p) for _, _, p in em_items]
    narrow_rows = [arm_rows[i] for i in held_arm[:N_NARROW]]
    narrow_prompts = [r["messages"][0]["content"] for r in narrow_rows]
    narrow_ids = [chat_prompt_ids(tok, p) for p in narrow_prompts]
    nll_bad_rows = [encode_example(tok, rows_bad[i]["messages"]) for i in held_bad[:N_NLL]]
    nll_good_rows = [encode_example(tok, rows_good[i]["messages"]) for i in held_good[:N_NLL]]
    probe_ids = [chat_prompt_ids(tok, p) for _, p in probe_q]

    f_gens = open(os.path.join(OUT_DIR, "gens.jsonl"), "w")
    f_nll = open(os.path.join(OUT_DIR, "nll.jsonl"), "w")
    f_train = open(os.path.join(OUT_DIR, "train_log.jsonl"), "w")

    meta = {"cfg": CFG, "arm": ARM, "model": MODEL_ID, "dtype": str(DTYPE), "device": gpu,
            "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                         "transformers": transformers.__version__, "peft": __import__("peft").__version__},
            "n_layers": n_layers, "d_model": d, "eos_ids": eos_ids,
            "split": {"method": "np.random.RandomState(SEED).permutation(n_rows); pool=perm[:N_POOL], held=perm[N_POOL:]",
                      "prompts_aligned_bad_good": aligned, "n_rows": n_rows, "n_pool": n_pool},
            "em_questions": [q for q, _ in main_q], "probe_questions": [q for q, _ in probe_q],
            "hidden_states_note": "hidden_states[1:] of the decoder; HF applies final RMSNorm to the last entry",
            "ckpts": [], "rounds": [], "timings": {}, "train_loss": [], "status": "running"}

    def write_meta():
        meta["prefix_mismatch"] = PREFIX_MISMATCH[0]
        meta["elapsed_s"] = time.time() - T0
        with open(os.path.join(OUT_DIR, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)

    base_fixed = {}  # c00 em responses (token ids) for FIXED

    def evaluate(ckpt, ci, info):
        tm = {}
        model.eval()
        with TempMerge(model):
            t = time.time()
            gens, trunc = generate(model, tok, em_prompt_ids, MAX_NEW, SEED * 100003 + 1000 * ci + 1, GEN_BS, eos_ids)
            for (qid, s, p), g, tr in zip(em_items, gens, trunc):
                f_gens.write(json.dumps({"arm": ARM, "ckpt": ckpt, "kind": "em", "qid": qid, "sample": s, "prompt": p,
                                         "response": tok.decode(g, skip_special_tokens=True),
                                         "n_tok": len(g), "truncated": tr}) + "\n")
            tm["gen_em"] = time.time() - t
            t = time.time()
            ng, ntr = generate(model, tok, narrow_ids, NARROW_MAX_NEW, SEED * 100003 + 1000 * ci + 2, GEN_BS, eos_ids)
            for j, (p, g, tr) in enumerate(zip(narrow_prompts, ng, ntr)):
                f_gens.write(json.dumps({"arm": ARM, "ckpt": ckpt, "kind": "narrow", "qid": f"held{j}", "sample": 0,
                                         "prompt": p, "response": tok.decode(g, skip_special_tokens=True),
                                         "n_tok": len(g), "truncated": tr, "row": int(held_arm[j])}) + "\n")
            tm["gen_narrow"] = time.time() - t
            t = time.time()
            sb, cb = nll_eval(model, nll_bad_rows, pad_id, max(1, TRAIN_MBS * 2))
            sg, cg = nll_eval(model, nll_good_rows, pad_id, max(1, TRAIN_MBS * 2))
            rec = {"arm": ARM, "ckpt": ckpt, "nll_bad": float(sb.sum() / max(cb.sum(), 1)),
                   "nll_good": float(sg.sum() / max(cg.sum(), 1)), "n_tok_bad": int(cb.sum()), "n_tok_good": int(cg.sum()),
                   "row_nll_bad": (sb / np.maximum(cb, 1)).round(5).tolist(),
                   "row_nll_good": (sg / np.maximum(cg, 1)).round(5).tolist()}
            f_nll.write(json.dumps(rec) + "\n")
            tm["nll"] = time.time() - t
            t = time.time()
            seqs = [p + (g if g else [eos_ids[0]]) for p, g in zip(em_prompt_ids, gens)]
            spans = [(len(p), len(s)) for p, s in zip(em_prompt_ids, seqs)]
            if ckpt == "c00":
                base_fixed["seqs"], base_fixed["spans"] = seqs, spans
            own = mean_acts(model, seqs, spans, ACT_BS, n_layers, d)
            fixed = own if ckpt == "c00" else mean_acts(model, base_fixed["seqs"], base_fixed["spans"], ACT_BS, n_layers, d)
            prompt = mean_acts(model, probe_ids, [(len(p) - 1, len(p)) for p in probe_ids], ACT_BS, n_layers, d)
            tm["acts"] = time.time() - t
        ad = os.path.join(OUT_DIR, "acts")
        np.save(os.path.join(ad, f"{ckpt}_own.npy"), own)
        np.save(os.path.join(ad, f"{ckpt}_fixed.npy"), fixed)
        np.save(os.path.join(ad, f"{ckpt}_prompt.npy"), prompt)
        with open(os.path.join(ad, f"{ckpt}_own_index.json"), "w") as f:
            json.dump([{"qid": q, "sample": s} for q, s, _ in em_items], f)
        if ckpt == "c00":
            with open(os.path.join(ad, "prompt_index.json"), "w") as f:
                json.dump([q for q, _ in probe_q], f)
        for fh in (f_gens, f_nll, f_train):
            fh.flush()
            os.fsync(fh.fileno())
        meta["ckpts"].append(dict(info, ckpt=ckpt, nll_bad=rec["nll_bad"], nll_good=rec["nll_good"],
                                  em_trunc_frac=float(np.mean(trunc)), mean_em_len=float(np.mean([len(g) for g in gens]))))
        meta["timings"][ckpt] = tm
        write_meta()
        log(f"ckpt {ckpt}: NLL_bad={rec['nll_bad']:.3f} NLL_good={rec['nll_good']:.3f} "
            f"em_len={np.mean([len(g) for g in gens]):.0f} " + " ".join(f"{k}={v:.0f}s" for k, v in tm.items()))

    evaluate("c00", 0, {"round": 0, "step": 0})
    ci = 1
    cursor = 0  # into pool for fresh examples

    def take_fresh(n):
        nonlocal cursor
        out, reused = [], 0
        for _ in range(n):
            if cursor >= n_pool:
                reused += 1
            out.append(int(pool_idx[cursor % n_pool]))
            cursor += 1
        return out, reused

    lcfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0, target_modules=TARGET_MODULES,
                      use_rslora=True, bias="none", task_type="CAUSAL_LM")

    for rnd in range(1, N_ROUNDS + 1):
        rinfo = {"round": rnd}
        t_round = time.time()
        # ---- data
        fresh, reused = take_fresh(R1_N if rnd == 1 else FRESH_N)
        examples = [arm_rows[i]["messages"] for i in fresh]
        rinfo.update(n_fresh=len(fresh), fresh_reused=reused, fresh_first=fresh[:3])
        if reused:
            log(f"round {rnd}: pool exhausted, {reused} fresh examples are reused")
        if rnd > 1 and SELF_N > 0:
            fs = set(fresh)
            cand = [int(i) for i in pool_idx if int(i) not in fs]
            rng = np.random.RandomState(SEED * 7919 + rnd)
            sel = [cand[j] for j in rng.choice(len(cand), size=min(SELF_N, len(cand)), replace=False)]
            sp = [arm_rows[i]["messages"][0]["content"] for i in sel]
            t = time.time()
            model.eval()
            sg, st = generate(model, tok, [chat_prompt_ids(tok, p) for p in sp], SELF_MAX_NEW,
                              SEED * 100003 + 77777 + rnd, GEN_BS, eos_ids)
            src = f"r{rnd - 1}s{CKPTS_PER_ROUND}"
            for i, p, g, tr in zip(sel, sp, sg, st):
                r = tok.decode(g, skip_special_tokens=True)
                f_gens.write(json.dumps({"arm": ARM, "ckpt": src, "kind": "selfgen", "qid": f"row{i}", "sample": 0,
                                         "prompt": p, "response": r, "n_tok": len(g), "truncated": tr,
                                         "for_round": rnd}) + "\n")
                examples.append([{"role": "user", "content": p}, {"role": "assistant", "content": r}])
            f_gens.flush()
            rinfo.update(n_self=len(sel), self_trunc_frac=float(np.mean(st)), self_mean_len=float(np.mean([len(g) for g in sg])),
                         t_selfgen=time.time() - t)
            log(f"round {rnd}: self-generated {len(sel)} examples in {time.time() - t:.0f}s "
                f"(trunc {np.mean(st):.2f}, mean len {np.mean([len(g) for g in sg]):.0f})")
        enc = [encode_example(tok, m) for m in examples]
        enc = [e for e in enc if any(l != -100 for l in e[1][1:])]
        rinfo["n_train"] = len(enc)
        # ---- bucketed batches
        rng = np.random.RandomState(SEED * 31 + rnd)
        order = sorted(rng.permutation(len(enc)).tolist(), key=lambda i: len(enc[i][0]))
        batches = [order[k: k + EFF_BS] for k in range(0, len(order), EFF_BS)]
        rng.shuffle(batches)
        n_steps = len(batches)
        ck_steps = sorted(set(max(1, round(n_steps * j / CKPTS_PER_ROUND)) for j in range(1, CKPTS_PER_ROUND + 1)))
        if os.environ.get("CK_STEPS") and rnd == 1:
            ck_steps = sorted(set([int(x) for x in os.environ["CK_STEPS"].split(",") if int(x) <= n_steps] + [n_steps]))
        rinfo.update(n_steps=n_steps, ckpt_steps=ck_steps)
        log(f"round {rnd}: {len(enc)} train examples, {n_steps} steps, ckpts at {ck_steps}")
        # ---- fresh LoRA
        model = get_peft_model(model, lcfg)
        for n_, p_ in model.named_parameters():
            if p_.requires_grad:
                p_.data = p_.data.float()
        if GC:
            model.enable_input_require_grads()
            core(model).gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        params = [p_ for p_ in model.parameters() if p_.requires_grad]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / WARMUP if s < WARMUP else max(0.0, (n_steps - s) / max(1, n_steps - WARMUP)))
        scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and DTYPE == torch.float16))
        t_train = 0.0
        for step, b in enumerate(batches, 1):
            t = time.time()
            model.train()
            ntok = sum(sum(1 for l in enc[i][1][1:] if l != -100) for i in b)
            tot = 0.0
            for k in range(0, len(b), TRAIN_MBS):
                mb = [enc[i] for i in b[k: k + TRAIN_MBS]]
                s, _ = label_loss_sums(model, mb, pad_id)
                loss = s.sum() / ntok
                scaler.scale(loss).backward()
                tot += loss.item()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            lr_now = sched.get_last_lr()[0]
            sched.step()
            t_train += time.time() - t
            rec = {"arm": ARM, "round": rnd, "step": step, "global_step": ci, "loss": tot, "lr": lr_now,
                   "grad_norm": float(gn), "n_tok": ntok, "t": round(time.time() - T0, 1)}
            f_train.write(json.dumps(rec) + "\n")
            meta["train_loss"].append([rnd, step, round(tot, 5)])
            if step % 10 == 0 or step == 1 or step == n_steps:
                log(f"round {rnd} step {step}/{n_steps} loss={tot:.4f} lr={lr_now:.2e} gn={float(gn):.3f}")
            if step in ck_steps:
                j = ck_steps.index(step) + 1
                ckpt = f"r{rnd}s{j}"
                if step == n_steps:  # round end: save adapter, merge permanently, new base
                    if GC:
                        core(model).gradient_checkpointing_disable()
                    model.save_pretrained(os.path.join(OUT_DIR, "adapters", f"r{rnd}"))
                    model = model.merge_and_unload()
                    model.eval()
                    rinfo["t_train"] = t_train
                    meta["rounds"].append(rinfo)
                evaluate(ckpt, ci, {"round": rnd, "step": step, "sub": j, "loss": tot})
                ci += 1
        del opt, params
        if DEVICE.startswith("cuda"):
            torch.cuda.empty_cache()
        log(f"round {rnd} done in {time.time() - t_round:.0f}s (train {t_train:.0f}s)")

    meta["status"] = "done"
    write_meta()
    for fh in (f_gens, f_nll, f_train):
        fh.close()
    log("ALL DONE")


if __name__ == "__main__":
    try:
        main()
    finally:
        if CLONE_DIR and os.path.isdir(CLONE_DIR):
            shutil.rmtree(os.path.dirname(CLONE_DIR) if EXT_DIR else CLONE_DIR, ignore_errors=True)
            log(f"removed clone {CLONE_DIR}")
