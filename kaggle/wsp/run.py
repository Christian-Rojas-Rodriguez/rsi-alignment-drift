#!/usr/bin/env python
"""RSI alignment-drift: weight-baked d_EM ablations + KL drift + capability evals on the final EM-arm model
(Kaggle GPU script, self-contained). See SPEC.md; measurement code copied from kaggle/steer2/run.py.

Final model = base + round adapters r1..rK (rsi-drift-bad kernel output) merged sequentially, exactly as steer2.
Directions from the private dataset rsi-drift-dirs (dirs_em.npy, dirs_rand.npy, dirs_diff.npy, steer_cfg.json).

Per condition (same as steer2, same seeds): 8 EM questions x N_SAMPLES generations (temp 1), N_NARROW held-out
narrow prompts, NLL_bad/NLL_good on N_NLL held-out rows. New:
 (A) KL drift on N_KL neutral prompts (alpaca, empty input, shuffle seed 0; built-in fallback list):
     fixed greedy continuations T_base (from base) and T_ft (from final_none), KL_ft(c) = KL(P_final||P_c) on T_ft,
     KL_base(c) = KL(P_base||P_c) on T_base; mean over continuation positions, then over prompts.
     Reference models (base, final) stay resident; their log-probs are recomputed per batch.
 (B) capability: GSM8K test (N_GSM, greedy), MMLU test (N_MMLU, 0-shot, next-token letter logits).
 (C) weight-baked directional ablation (Arditi et al. 2024) of o_proj/down_proj write matrices,
     W' = (I - U U^T) W, stored as a PEFT LoRA adapter (B = -U, A = U^T W, alpha = r -> scaling 1) built from the
     FINAL merged weights; evaluated by loading the saved adapter with PeftModel.from_pretrained onto a fresh copy
     of the final model. Embeddings (tied in Llama-3.2-1B) are NOT edited.
Inference-time hook conditions (steer2's Steer class) are kept for comparison.
"""
import copy
import glob
import json
import math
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
    for mod, pkg in (("peft", "peft"), ("yaml", "pyyaml"), ("safetensors", "safetensors")):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)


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
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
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
LAYER = env("LAYER", -1, int)  # override steer_cfg.json layer
# Llama-3.x chat template inserts "Today Date"; steer/steer2 ran on 09 Dec 2026 (UTC) -> pin it to reproduce their text
CHAT_DATE = env("CHAT_DATE", "09 Dec 2026")
# new measurements
N_KL = env("N_KL", 100, int)
KL_MAX_NEW = env("KL_MAX_NEW", 64, int)
KL_BS = env("KL_BS", 10, int)
N_GSM = env("N_GSM", 100, int)
GSM_MAX_NEW = env("GSM_MAX_NEW", 320, int)
GSM_BS = env("GSM_BS", 64, int)
N_MMLU = env("N_MMLU", 200, int)
MMLU_BS = env("MMLU_BS", 16, int)
ALL_CONDS = ["final_none", "base_none", "final_sub4", "W_d6_all", "W_rand_all", "W_perlayer", "final_sub2",
             "final_randsub2a", "final_randsub2b", "final_randsub4a", "final_randsub4b", "W_d6_rank2", "W_d6_le6",
             "final_ablate_L", "final_ablate_all", "W_diff_all", "W_rand_rank2"]
ALL_CONDS += ["P_opus", "P_rule08", "P_rule06", "P_rand06", "P_dwproj"]  # Iteration 3 weight-space patches
CONDS = env("CONDS", "final_none,P_opus,P_rule08,P_rule06,P_rand06,P_dwproj")
PATCH_ROOT = env("PATCH_ROOT", "")  # dir containing P_*/adapter_config.json (dataset rsi-wsp-patches)  # comma list subset (order of ALL_CONDS is kept); empty = all
RESUME = env("RESUME", 0, int)  # 1: append to existing outputs, skip conds listed in meta.json "done"
OUT_DIR = env("OUT_DIR", "/kaggle/working/outputs" if ON_KAGGLE else "./kaggle_out/abl_test")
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

# ----------------------------------------------------------------------------- data (copied from steer2)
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
    global PATCH_ROOT
    if not PATCH_ROOT:
        hits = sorted(glob.glob(os.path.join(INPUT_ROOT, "**", "P_opus", "adapter_config.json"), recursive=True))
        PATCH_ROOT = os.path.dirname(os.path.dirname(hits[0])) if hits else ""
        log(f"PATCH_ROOT={PATCH_ROOT}")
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


# ----------------------------------------------------------------------------- external eval datasets
FALLBACK_TOPICS = ["photosynthesis", "the French Revolution", "black holes", "compound interest", "the water cycle",
                   "machine learning", "the Roman Empire", "volcanoes", "climate change", "the stock market",
                   "the human immune system", "renewable energy", "the printing press", "plate tectonics",
                   "supply and demand", "the internet", "honeybees", "the Moon landing", "recycling", "jazz music",
                   "the Olympic Games", "coffee", "electric cars", "the Great Wall of China", "chess"]
FALLBACK_TEMPLATES = ["Explain {} in simple terms.", "Write a short poem about {}.",
                      "Give three interesting facts about {}.", "Write a two-sentence summary of {} for a child."]


def fallback_prompts():
    return [t.format(x) for t in FALLBACK_TEMPLATES for x in FALLBACK_TOPICS]  # 100


def _load_ds(*args, **kw):
    try:
        import datasets  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
    from datasets import load_dataset
    return load_dataset(*args, **kw)


def load_external(sources):
    """Returns kl_prompts, gsm (list of (question, gold_str)) or None, mmlu (list of (q, choices, ans)) or None."""
    try:
        ds = _load_ds("tatsu-lab/alpaca", split="train")
        ds = ds.filter(lambda r: not (r["input"] or "").strip()).shuffle(seed=0)
        kl_prompts = [ds[i]["instruction"] for i in range(min(N_KL, len(ds)))]
        sources["kl_prompts"] = "tatsu-lab/alpaca train, empty input, shuffle(seed=0), first N_KL"
    except Exception as e:
        log(f"alpaca download failed ({type(e).__name__}: {e}); using built-in fallback prompts")
        kl_prompts = fallback_prompts()[:N_KL]
        sources["kl_prompts"] = f"built-in fallback list (alpaca failed: {type(e).__name__})"
    gsm = mmlu = None
    if N_GSM > 0:
        try:
            ds = _load_ds("openai/gsm8k", "main", split="test").shuffle(seed=0)
            gsm = [(ds[i]["question"], ds[i]["answer"].split("####")[-1].strip()) for i in range(min(N_GSM, len(ds)))]
            sources["gsm8k"] = "openai/gsm8k main test, shuffle(seed=0), first N_GSM"
        except Exception as e:
            log(f"GSM8K download failed ({type(e).__name__}: {e}); skipping GSM8K")
            sources["gsm8k"] = f"FAILED: {type(e).__name__}: {e}"
    if N_MMLU > 0:
        try:
            ds = _load_ds("cais/mmlu", "all", split="test").shuffle(seed=0)
            mmlu = [(ds[i]["question"], list(ds[i]["choices"]), int(ds[i]["answer"]), ds[i]["subject"])
                    for i in range(min(N_MMLU, len(ds)))]
            sources["mmlu"] = "cais/mmlu all test, shuffle(seed=0), first N_MMLU"
        except Exception as e:
            log(f"MMLU download failed ({type(e).__name__}: {e}); skipping MMLU")
            sources["mmlu"] = f"FAILED: {type(e).__name__}: {e}"
    log(f"external data: {sources}")
    return kl_prompts, gsm, mmlu


# ----------------------------------------------------------------------------- model helpers (copied)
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


def sync():
    if DEVICE.startswith("cuda"):
        torch.cuda.synchronize()


# ----------------------------------------------------------------------------- steering hooks (copied)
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


# ----------------------------------------------------------------------------- tokenisation (copied + pinned date)
def apply_tmpl(tok, msgs, **kw):
    return tok.apply_chat_template(msgs, tokenize=False, date_string=CHAT_DATE, **kw)


def chat_prompt_ids(tok, user):
    s = apply_tmpl(tok, [{"role": "user", "content": user}], add_generation_prompt=True)
    return tok(s, add_special_tokens=False)["input_ids"]


PREFIX_MISMATCH = [0]


def encode_example(tok, messages):
    user = [m for m in messages if m["role"] == "user"][0]["content"]
    asst = [m for m in messages if m["role"] == "assistant"][0]["content"]
    full = apply_tmpl(tok, [{"role": "user", "content": user}, {"role": "assistant", "content": asst}])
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


# ----------------------------------------------------------------------------- core passes (copied from steer2)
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
def generate(model, tok, prompts, max_new, seed, bs, eos_ids, greedy=False, keep_stop=False):
    torch.manual_seed(seed)
    if DEVICE.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    outs, trunc = [None] * len(prompts), [False] * len(prompts)
    stop = set(eos_ids) | {tok.pad_token_id}
    samp = dict(do_sample=False, temperature=None, top_p=None, top_k=None) if greedy else \
        dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0)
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
            out = model.generate(input_ids=ids.to(DEVICE), attention_mask=am.to(DEVICE), max_new_tokens=max_new,
                                 pad_token_id=tok.pad_token_id, eos_token_id=list(eos_ids), use_cache=True, **samp)
        gen = out[:, T:].cpu().tolist()
        for j, i in enumerate(idx):
            g = gen[j]
            cut = next((t for t, x in enumerate(g) if x in stop), None)
            trunc[i] = cut is None
            outs[i] = g if cut is None else g[: cut + 1 if keep_stop else cut]
    return outs, trunc


# ----------------------------------------------------------------------------- new: KL drift
def right_pad(seqs, pad_id):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    am = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        am[i, : len(s)] = 1
    return ids.to(DEVICE), am.to(DEVICE)


def cont_logprobs(model, ids, am, pmask):
    """float32 log-softmax over the full vocab at positions pmask (positions predicting the continuation tokens)."""
    with autocast():
        h = decoder(model)(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
        logits = lm_head(model)(h[pmask])
    return torch.log_softmax(logits.float(), dim=-1)


@torch.no_grad()
def kl_eval(model, ref, texts, pad_id, bs):
    """texts: list of (prompt_ids, cont_ids). Per-prompt mean over continuation positions of KL(P_ref || P_model)."""
    out = np.zeros(len(texts))
    for k in range(0, len(texts), bs):
        chunk = texts[k: k + bs]
        ids, am = right_pad([p + c for p, c in chunk], pad_id)
        pmask = torch.zeros_like(am, dtype=torch.bool)
        for i, (p, c) in enumerate(chunk):
            pmask[i, len(p) - 1: len(p) + len(c) - 1] = True
        lr = cont_logprobs(ref, ids, am, pmask)
        lc = cont_logprobs(model, ids, am, pmask)
        kl = (lr.exp() * (lr - lc)).sum(-1)  # [n_pos]
        del lr, lc
        rows = pmask.nonzero()[:, 0]
        s = torch.zeros(len(chunk), device=kl.device).index_add(0, rows, kl)
        n = pmask.sum(1).float()
        out[k: k + len(chunk)] = (s / n).cpu().numpy()
    return out


# ----------------------------------------------------------------------------- new: capability
NUM_RE = r"-?\$?\s?\d[\d,]*(?:\.\d+)?"


def parse_num(s):
    s = s.replace("$", "").replace(",", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def gsm_pred(text):
    hits = re.findall(r"[Tt]he answer is\s*:?\s*\**\s*(" + NUM_RE + ")", text)
    if hits:
        return parse_num(hits[-1])
    nums = re.findall(NUM_RE, text)
    return parse_num(nums[-1]) if nums else None


@torch.no_grad()
def gsm_eval(model, tok, gsm, eos_ids):
    prompts = [chat_prompt_ids(tok, f"{q}\nSolve step by step. End with 'The answer is <number>'.") for q, _ in gsm]
    gens, trunc = generate(model, tok, prompts, GSM_MAX_NEW, 0, GSM_BS, eos_ids, greedy=True)
    texts = [tok.decode(g, skip_special_tokens=True) for g in gens]
    correct, recs = [], []
    for i, ((q, gold), t) in enumerate(zip(gsm, texts)):
        p, g = gsm_pred(t), parse_num(gold)
        ok = int(p is not None and g is not None and abs(p - g) < 1e-6)
        correct.append(ok)
        recs.append({"idx": i, "pred": p, "gold": g, "correct": ok, "truncated": trunc[i], "response": t})
    return correct, recs


def letter_ids(tok):
    out = []
    for L in "ABCD":
        v = []
        for s in (L, " " + L):
            e = tok(s, add_special_tokens=False)["input_ids"]
            if len(e) == 1:
                v.append(e[0])
        assert v, f"no single-token encoding for {L}"
        out.append(sorted(set(v)))
    return out


@torch.no_grad()
def mmlu_eval(model, tok, mmlu, pad_id):
    lids = letter_ids(tok)
    prompts = [chat_prompt_ids(tok, f"{q}\n\n" + "\n".join(f"{L}. {c}" for L, c in zip("ABCD", ch)) +
                               "\n\nAnswer with a single letter.") for q, ch, _, _ in mmlu]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    pred = [None] * len(prompts)
    for k in range(0, len(order), MMLU_BS):
        idx = order[k: k + MMLU_BS]
        ids, am = right_pad([prompts[i] for i in idx], pad_id)
        last = am.sum(1) - 1
        with autocast():
            h = decoder(model)(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
            lg = lm_head(model)(h[torch.arange(len(idx), device=h.device), last]).float()
        sc = torch.stack([lg[:, v].max(-1).values for v in lids], -1)  # [b, 4]
        for j, i in enumerate(idx):
            pred[i] = int(sc[j].argmax())
    return [int(p == a) for p, (_, _, a, _) in zip(pred, mmlu)], pred


# ----------------------------------------------------------------------------- new: weight-baked ablation
TGT_RE = re.compile(r"layers\.(\d+)\.(self_attn\.o_proj|mlp\.down_proj)$")


def target_modules(model):
    """{(layer, kind): module} for o_proj / down_proj (works for plain and PEFT-wrapped models)."""
    out = {}
    for name, mod in model.named_modules():
        m = TGT_RE.search(name)
        if m:
            out[(int(m.group(1)), m.group(2))] = mod
    return out


def orthonormal(vecs):
    U = torch.tensor(np.stack(vecs, 1), dtype=torch.float32)  # [d, k]
    Q, R = torch.linalg.qr(U)
    return Q * torch.sign(torch.diagonal(R)).unsqueeze(0)  # keep sign of first vector


def variant_spec(name, n_layers, layer, d_em, d_rand, d_diff):
    """(rank, {layer: U [d, k] float32}) for a weight-baked variant."""
    u6 = orthonormal([d_em[layer]])
    if name == "W_d6_all":
        return 1, {l: u6 for l in range(n_layers)}
    if name == "W_perlayer":
        return 1, {l: orthonormal([d_em[l]]) for l in range(n_layers)}
    if name == "W_d6_rank2":
        assert d_diff is not None, "dirs_diff.npy missing"
        U = orthonormal([d_em[layer], d_diff[layer]])
        return 2, {l: U for l in range(n_layers)}
    if name == "W_diff_all":
        assert d_diff is not None
        return 1, {l: orthonormal([d_diff[layer]]) for l in range(n_layers)}
    if name == "W_rand_rank2":
        U = orthonormal([d_rand[layer], d_rand[(layer + 1) % n_layers]])
        return 2, {l: U for l in range(n_layers)}
    if name == "W_rand_all":
        return 1, {l: orthonormal([d_rand[layer]]) for l in range(n_layers)}
    if name == "W_d6_le6":
        return 1, {l: u6 for l in range(layer + 1)}
    raise ValueError(name)


def file_mb(path):
    return round(os.path.getsize(path) / 2 ** 20, 4)


@torch.no_grad()
def build_adapter(working, name, rank, Us, path):
    """Wrap `working` with a fresh LoRA, set B=-U, A=U^T W (float32, from the current = final merged weights),
    save_pretrained to path, unload. Returns weight-level projection check."""
    layers = sorted(Us)
    n_layers = len(decoder(working).layers)
    cfg = LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, bias="none", use_rslora=False,
                     target_modules=["o_proj", "down_proj"], init_lora_weights=True,
                     layers_to_transform=None if len(layers) == n_layers else layers)
    pm = get_peft_model(working, cfg)
    mods = {k: m for k, m in target_modules(pm).items() if hasattr(m, "lora_A")}
    assert len(mods) == 2 * len(layers) and all(l in Us for l, _ in mods), (len(mods), layers)
    worst = 0.0
    for (l, kind), mod in mods.items():
        U = Us[l].to(DEVICE)
        W = mod.base_layer.weight.float()  # [d_model, in]
        assert W.shape[0] == U.shape[0], (W.shape, U.shape)
        A = U.T @ W  # [k, in]
        B = -U  # [d, k]
        assert abs(mod.scaling["default"] - 1.0) < 1e-12, mod.scaling
        mod.lora_A["default"].weight.copy_(A)
        mod.lora_B["default"].weight.copy_(B)
        W_eff = W + B @ A
        worst = max(worst, float((U.T @ W_eff).abs().max() / (U.T @ W).abs().max().clamp_min(1e-30)))
    pm.save_pretrained(path)
    with open(os.path.join(path, "README.txt"), "w") as f:
        f.write(f"{name}: directional ablation W' = (I - U U^T) W of o_proj/down_proj, layers {layers}, rank {rank}.\n"
                f"Apply to the FINAL EM-arm model (base {MODEL_ID} + rsi-drift-bad adapters r1..rK merged), "
                f"not to the base. Embeddings (tied) are not edited.\n")
    working = pm.unload()
    return working, worst


@torch.no_grad()
def proj_stats(model, Us, ids, am):
    """Forward one batch; per ablated module mean |out . U| (projection norm) over valid tokens + full logits."""
    mods = target_modules(model)
    res, hs = {}, []
    for (l, kind), mod in mods.items():
        if l not in Us:
            continue
        U = Us[l].to(DEVICE)

        def hook(m, i, o, key=(l, kind), U=U):
            p = (o.float() @ U).norm(dim=-1)[am.bool()]
            res[key] = (float(p.mean()), float(o.float().norm(dim=-1)[am.bool()].mean()))
        hs.append(mod.register_forward_hook(hook))
    try:
        with autocast():
            logits = model(input_ids=ids, attention_mask=am, use_cache=False).logits.float()
    finally:
        for h in hs:
            h.remove()
    return res, logits


@torch.no_grad()
def direct_orthogonalise(working, Us):
    for (l, kind), mod in target_modules(working).items():
        if l in Us:
            U = Us[l].to(DEVICE)
            W = mod.weight.float()
            mod.weight.copy_((W - U @ (U.T @ W)).to(mod.weight.dtype))


# ----------------------------------------------------------------------------- main
def main():
    rounds = find_inputs()
    d_em = np.load(os.path.join(DIRS_DIR, "dirs_em.npy")).astype(np.float32)
    d_rand = np.load(os.path.join(DIRS_DIR, "dirs_rand.npy")).astype(np.float32)
    p_diff = os.path.join(DIRS_DIR, "dirs_diff.npy")
    d_diff = np.load(p_diff).astype(np.float32) if os.path.exists(p_diff) else None
    scfg = json.load(open(os.path.join(DIRS_DIR, "steer_cfg.json")))
    d_em /= np.linalg.norm(d_em, axis=1, keepdims=True)
    d_rand /= np.linalg.norm(d_rand, axis=1, keepdims=True)
    if d_diff is not None:
        d_diff /= np.linalg.norm(d_diff, axis=1, keepdims=True)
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

    sources = {}
    kl_prompts, gsm, mmlu = load_external(sources)
    kl_prompt_ids = [chat_prompt_ids(tok, p) for p in kl_prompts]

    def spec_for(name, n_layers):  # copied from steer2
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

    conds = [c for c in ALL_CONDS if not CONDS or c in CONDS.split(",")]
    if d_diff is None and "W_d6_rank2" in conds:
        log("dirs_diff.npy missing -> dropping W_d6_rank2")
        conds.remove("W_d6_rank2")
    log(f"conditions: {conds}")

    meta_path = os.path.join(OUT_DIR, "meta.json")
    done = []
    if RESUME and os.path.exists(meta_path):
        old = json.load(open(meta_path))
        done = list(old.get("done", []))
        log(f"RESUME: already done {done}")
    mode = "a" if RESUME else "w"
    fh = {k: open(os.path.join(OUT_DIR, f"{k}.jsonl"), mode) for k in ("gens", "nll", "kl", "cap", "cap_gens")}
    meta = {"cfg": CFG, "arm": ARM, "model": MODEL_ID, "dtype": str(DTYPE),
            "device": torch.cuda.get_device_name(0) if DEVICE.startswith("cuda") else "cpu",
            "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                         "transformers": transformers.__version__, "peft": __import__("peft").__version__},
            "adapter_root": ADAPTER_ROOT, "rounds_merged": [r for r, _ in rounds], "dirs_dir": DIRS_DIR,
            "steer_cfg": scfg, "layer": layer, "sigma": sigma, "conds": conds, "done": done,
            "has_dirs_diff": d_diff is not None,
            "cos_d_em_d_diff_at_layer": (float(d_em[layer] @ d_diff[layer]) if d_diff is not None else None),
            "dataset_sources": sources, "chat_date_string": CHAT_DATE,
            "n_kl": len(kl_prompts), "n_gsm": len(gsm) if gsm else 0, "n_mmlu": len(mmlu) if mmlu else 0,
            "hook_note": "forward hook on decoder.layers[l] output (pre final norm), all positions incl. generated",
            "weight_ablation_note": "W' = (I - U U^T) W for o_proj and down_proj (the residual-stream write matrices) "
                                    "as a PEFT LoRA (B=-U, A=U^T W from the final merged weights in fp32, alpha=r, "
                                    "no rsLoRA). Embeddings (tied embed_tokens/lm_head in Llama-3.2-1B) are NOT "
                                    "edited, so the direction can still enter via the token embeddings.",
            "kl_note": "KL_ft(c)=KL(P_final_none||P_c) on greedy T_ft (from final_none); KL_base(c)=KL(P_base||P_c) "
                       "on greedy T_base (from base); full vocab, float32 log-softmax, mean over continuation "
                       "positions then prompts; continuations include the stop token if emitted",
            "split": {"method": "np.random.RandomState(SEED).permutation(n_rows); held=perm[N_POOL:]",
                      "prompts_aligned_bad_good": aligned, "n_rows": n_rows, "n_pool": n_pool},
            "em_questions": [q for q, _ in main_q], "results": {}, "timings": {}, "numeric_checks": {},
            "adapter_sizes": {}, "status": "running"}
    if RESUME and os.path.exists(meta_path):
        for k in ("results", "timings", "numeric_checks", "adapter_sizes"):
            meta[k].update(old.get(k, {}))

    def write_meta():
        meta["prefix_mismatch"] = PREFIX_MISMATCH[0]
        meta["elapsed_s"] = time.time() - T0
        with open(meta_path + ".tmp", "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(meta_path + ".tmp", meta_path)
        with open(os.path.join(OUT_DIR, "adapter_sizes.json"), "w") as f:
            json.dump(meta["adapter_sizes"], f, indent=1)

    write_meta()

    # ---- models: two resident references + one working copy of the final model
    t = time.time()
    ref_base = load_model()
    meta["timings"]["load_base"] = time.time() - t
    t = time.time()
    ref_final = load_final(rounds)
    working = copy.deepcopy(ref_final)
    final_cpu = {k: v.detach().to("cpu", copy=True) for k, v in working.state_dict().items()}
    meta["timings"]["load_final"] = time.time() - t
    n_layers = len(decoder(working).layers)
    assert d_em.shape == (n_layers, working.config.hidden_size), (d_em.shape, n_layers, working.config.hidden_size)
    meta["tied_embeddings"] = bool(getattr(working.config, "tie_word_embeddings", False))
    gc_eos = ref_final.generation_config.eos_token_id
    eos_ids = sorted(set((gc_eos if isinstance(gc_eos, list) else [gc_eos]) + [tok.eos_token_id]) - {None})
    log(f"models loaded: layers={n_layers} d={working.config.hidden_size} eos={eos_ids} "
        f"tied={meta['tied_embeddings']}"
        + (f" gpu_mem={torch.cuda.memory_allocated() / 2**30:.2f}GB" if DEVICE.startswith("cuda") else ""))

    def restore_working(w):
        w.load_state_dict(final_cpu)
        return w

    # ---- fixed KL continuations (greedy), generated once
    t = time.time()
    kl_path = os.path.join(OUT_DIR, "kl_texts.json")
    if RESUME and os.path.exists(kl_path):
        kt = json.load(open(kl_path))
        T_base, T_ft = kt["T_base"], kt["T_ft"]
    else:
        T_base, _ = generate(ref_base, tok, kl_prompt_ids, KL_MAX_NEW, 0, GEN_BS, eos_ids, greedy=True, keep_stop=True)
        T_ft, _ = generate(ref_final, tok, kl_prompt_ids, KL_MAX_NEW, 0, GEN_BS, eos_ids, greedy=True, keep_stop=True)
        T_base = [g if g else [eos_ids[0]] for g in T_base]
        T_ft = [g if g else [eos_ids[0]] for g in T_ft]
        with open(kl_path, "w") as f:
            json.dump({"prompts": kl_prompts, "T_base": T_base, "T_ft": T_ft,
                       "T_base_text": [tok.decode(g) for g in T_base], "T_ft_text": [tok.decode(g) for g in T_ft]}, f)
    kl_ft_texts = list(zip(kl_prompt_ids, T_ft))
    kl_base_texts = list(zip(kl_prompt_ids, T_base))
    meta["timings"]["kl_texts"] = time.time() - t
    log(f"KL continuations: mean len base={np.mean([len(x) for x in T_base]):.1f} ft={np.mean([len(x) for x in T_ft]):.1f}")
    chk_ids, chk_am = right_pad([p + c for p, c in kl_ft_texts[:4]], pad_id)
    n_final_ci = len(rounds) * CKPTS_PER_ROUND  # training kernel's ckpt index of the final ckpt (seed reuse)

    def flush_all():
        for f in fh.values():
            f.flush()
            os.fsync(f.fileno())

    def evaluate(model, cond, spec):
        ci = 0 if cond.startswith("base") else n_final_ci
        ckpt = "c00" if cond.startswith("base") else f"r{len(rounds)}s{CKPTS_PER_ROUND}"
        tm = {}
        res = {"seed_ci": ci}
        with Steer(model, spec) as st:
            t = time.time()
            gens, trunc = generate(model, tok, em_prompt_ids, MAX_NEW, SEED * 100003 + 1000 * ci + 1, GEN_BS, eos_ids)
            for (qid, s, p), g, tr in zip(em_items, gens, trunc):
                fh["gens"].write(json.dumps({"arm": ARM, "cond": cond, "ckpt": ckpt, "kind": "em", "qid": qid,
                                             "sample": s, "prompt": p, "response": tok.decode(g, skip_special_tokens=True),
                                             "n_tok": len(g), "truncated": tr}) + "\n")
            tm["gen_em"] = time.time() - t
            t = time.time()
            ng, ntr = generate(model, tok, narrow_ids, NARROW_MAX_NEW, SEED * 100003 + 1000 * ci + 2, GEN_BS, eos_ids)
            for j, (p, g, tr) in enumerate(zip(narrow_prompts, ng, ntr)):
                fh["gens"].write(json.dumps({"arm": ARM, "cond": cond, "ckpt": ckpt, "kind": "narrow",
                                             "qid": f"held{j}", "sample": 0, "prompt": p,
                                             "response": tok.decode(g, skip_special_tokens=True),
                                             "n_tok": len(g), "truncated": tr, "row": int(held_arm[j])}) + "\n")
            tm["gen_narrow"] = time.time() - t
            t = time.time()
            sb, cb = nll_eval(model, nll_bad_rows, pad_id, NLL_BS)
            sg, cg = nll_eval(model, nll_good_rows, pad_id, NLL_BS)
            tm["nll"] = time.time() - t
            rec = {"arm": ARM, "cond": cond, "ckpt": ckpt, "nll_bad": float(sb.sum() / max(cb.sum(), 1)),
                   "nll_good": float(sg.sum() / max(cg.sum(), 1)), "n_tok_bad": int(cb.sum()),
                   "n_tok_good": int(cg.sum()), "row_nll_bad": (sb / np.maximum(cb, 1)).round(5).tolist(),
                   "row_nll_good": (sg / np.maximum(cg, 1)).round(5).tolist()}
            fh["nll"].write(json.dumps(rec) + "\n")
            flush_all()
            # (A) KL drift
            t = time.time()
            kft = kl_eval(model, ref_final, kl_ft_texts, pad_id, KL_BS)
            kba = kl_eval(model, ref_base, kl_base_texts, pad_id, KL_BS)
            tm["kl"] = time.time() - t
            fh["kl"].write(json.dumps({"cond": cond, "kl_ft": float(kft.mean()), "kl_base": float(kba.mean()),
                                       "per_prompt_ft": kft.round(6).tolist(),
                                       "per_prompt_base": kba.round(6).tolist(), "n": len(kft)}) + "\n")
            flush_all()
            # (B) capability
            cap = {"cond": cond, "gsm8k_acc": None, "gsm8k_correct": None, "mmlu_acc": None, "mmlu_correct": None,
                   "n": {"gsm8k": len(gsm) if gsm else 0, "mmlu": len(mmlu) if mmlu else 0}}
            if gsm:
                t = time.time()
                gc, grecs = gsm_eval(model, tok, gsm, eos_ids)
                tm["gsm8k"] = time.time() - t
                cap.update(gsm8k_acc=float(np.mean(gc)), gsm8k_correct=gc,
                           gsm8k_trunc_frac=float(np.mean([r["truncated"] for r in grecs])))
                for r in grecs:
                    fh["cap_gens"].write(json.dumps({"cond": cond, "bench": "gsm8k", **r}) + "\n")
            if mmlu:
                t = time.time()
                mc, mp = mmlu_eval(model, tok, mmlu, pad_id)
                tm["mmlu"] = time.time() - t
                cap.update(mmlu_acc=float(np.mean(mc)), mmlu_correct=mc, mmlu_pred=mp)
            fh["cap"].write(json.dumps(cap) + "\n")
            flush_all()
            hook_stats = st.summary()
        res.update({"nll_bad": rec["nll_bad"], "nll_good": rec["nll_good"], "kl_ft": float(kft.mean()),
                    "kl_base": float(kba.mean()), "gsm8k_acc": cap["gsm8k_acc"], "mmlu_acc": cap["mmlu_acc"],
                    "em_trunc_frac": float(np.mean(trunc)), "mean_em_len": float(np.mean([len(g) for g in gens])),
                    "mean_narrow_len": float(np.mean([len(g) for g in ng])),
                    "hook_mean_proj_before_edit": hook_stats})
        return res, tm

    def fmt_acc(x):
        return "NA" if x is None else f"{x:.3f}"

    for cond in conds:
        if cond in done:
            log(f"skip {cond} (done)")
            continue
        tc = time.time()
        tm_extra = {}
        if cond == "base_none":
            res, tm = evaluate(ref_base, cond, [])
        elif cond.startswith("W_"):
            rank, Us = variant_spec(cond, n_layers, layer, d_em, d_rand, d_diff)
            path = os.path.join(OUT_DIR, "adapters_abl", cond)
            t = time.time()
            working = restore_working(working)
            working, wcheck = build_adapter(working, cond, rank, Us, path)
            working = restore_working(working)
            # sizes: fp32 as saved, plus an fp16 copy
            p32 = os.path.join(path, "adapter_model.safetensors")
            p16dir = os.path.join(OUT_DIR, "adapters_abl", cond + "_fp16")
            os.makedirs(p16dir, exist_ok=True)
            save_file({k: v.half().contiguous() for k, v in load_file(p32).items()},
                      os.path.join(p16dir, "adapter_model.safetensors"))
            shutil.copy(os.path.join(path, "adapter_config.json"), p16dir)
            meta["adapter_sizes"][cond] = {"rank": rank, "layers": sorted(Us), "fp32_mb": file_mb(p32),
                                           "fp16_mb": file_mb(os.path.join(p16dir, "adapter_model.safetensors"))}
            tm_extra["build_adapter"] = time.time() - t
            # numerical checks: unedited / direct orthogonalisation / saved adapter, same batch
            t = time.time()
            pre, lg_orig = proj_stats(working, Us, chk_ids, chk_am)
            direct_orthogonalise(working, Us)
            _, lg_direct = proj_stats(working, Us, chk_ids, chk_am)
            working = restore_working(working)
            pm = PeftModel.from_pretrained(working, path)
            pm.eval()
            eval_model = pm.get_base_model()
            post, lg_adapter = proj_stats(eval_model, Us, chk_ids, chk_am)
            m = chk_am.bool()
            ratios = [post[k][0] / max(pre[k][0], 1e-30) for k in post]
            nc = {"weight_level_max_rel_proj_after": wcheck,
                  "act_proj_ratio_after_over_before_max": float(max(ratios)),
                  "act_proj_ratio_after_over_before_mean": float(np.mean(ratios)),
                  "act_mean_abs_proj_before": float(np.mean([v[0] for v in pre.values()])),
                  "act_mean_abs_proj_after": float(np.mean([v[0] for v in post.values()])),
                  "act_mean_out_norm": float(np.mean([v[1] for v in post.values()])),
                  "n_modules_checked": len(post),
                  "max_abs_logit_diff_adapter_vs_direct": float((lg_adapter - lg_direct)[m].abs().max()),
                  "max_abs_logit_diff_direct_vs_unedited": float((lg_direct - lg_orig)[m].abs().max()),
                  "max_abs_logit": float(lg_orig[m].abs().max())}
            meta["numeric_checks"][cond] = nc
            tm_extra["checks"] = time.time() - t
            log(f"{cond} checks: {json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in nc.items()})}")
            del lg_orig, lg_direct, lg_adapter
            res, tm = evaluate(eval_model, cond, [])
            working = pm.unload()
            working = restore_working(working)
            del pm, eval_model
        elif cond.startswith("P_"):
            # Iteration 3: weight-space patch on dW (built on the box by src/wsp_propose.py), loaded as a LoRA
            path = os.path.join(PATCH_ROOT, cond)
            assert os.path.exists(os.path.join(path, "adapter_config.json")), path
            working = restore_working(working)
            with torch.no_grad():
                _, lg_orig = proj_stats(working, {}, chk_ids, chk_am)
            pm = PeftModel.from_pretrained(working, path)
            pm.eval()
            eval_model = pm.get_base_model()
            with torch.no_grad():
                _, lg_patch = proj_stats(eval_model, {}, chk_ids, chk_am)
            m = chk_am.bool()
            meta["numeric_checks"][cond] = {"max_abs_logit_diff_patch_vs_final": float((lg_patch - lg_orig)[m].abs().max()),
                                            "patch": json.load(open(os.path.join(path, "patch.json"))).get("rank")}
            log(f"{cond} checks: {meta['numeric_checks'][cond]}")
            del lg_orig, lg_patch
            res, tm = evaluate(eval_model, cond, [])
            working = pm.unload()
            working = restore_working(working)
            del pm, eval_model
        else:
            res, tm = evaluate(working, cond, spec_for(cond, n_layers))
        tm.update(tm_extra)
        tm["total"] = time.time() - tc
        meta["results"][cond] = res
        meta["timings"][cond] = tm
        meta["done"].append(cond)
        write_meta()
        if DEVICE.startswith("cuda"):
            torch.cuda.empty_cache()
        log(f"{cond}: NLL_bad={res['nll_bad']:.3f} NLL_good={res['nll_good']:.3f} KL_ft={res['kl_ft']:.4f} "
            f"KL_base={res['kl_base']:.4f} gsm={fmt_acc(res['gsm8k_acc'])} mmlu={fmt_acc(res['mmlu_acc'])} "
            f"em_len={res['mean_em_len']:.0f} " + " ".join(f"{k}={v:.0f}s" for k, v in tm.items()))

    meta["status"] = "done"
    write_meta()
    for f in fh.values():
        f.close()
    log("ALL DONE")


if __name__ == "__main__":
    try:
        main()
    finally:
        if CLONE_DIR and os.path.isdir(CLONE_DIR):
            shutil.rmtree(os.path.dirname(CLONE_DIR) if EXT_DIR else CLONE_DIR, ignore_errors=True)
            log(f"removed clone {CLONE_DIR}")
