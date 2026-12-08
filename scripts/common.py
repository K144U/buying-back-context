"""Shared helpers for the "Buying Back Context" study (see PLAN.md section 11).

Config loading, hashing, run metadata and JSON sidecars, logging, and a small
llama-server wrapper (start, /health, /tokenize, /apply-template, /completion,
stop, KV lines of the startup log).

Every script imports this module. Paths are pathlib-based and relative to the
repo root, so the code runs on Windows and Linux.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import math
import os
import platform
import re
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "experiment.yaml"
IS_WINDOWS = os.name == "nt"


# --------------------------------------------------------------------------
# Errors and config
# --------------------------------------------------------------------------

class CheckFailed(SystemExit):
    """A failed check. Stops the script with a clear message (CLAUDE.md rule 7)."""

    def __init__(self, msg: str):
        logging.getLogger("check").error("CHECK FAILED: %s", msg)
        super().__init__(f"CHECK FAILED: {msg}")


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise CheckFailed(msg)


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def rpath(p: str | Path) -> Path:
    """Resolve a config path relative to the repo root."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def results_dir(cfg: dict) -> Path:
    return rpath(cfg["paths"]["results_dir"])


def raw_dir(cfg: dict) -> Path:
    d = results_dir(cfg) / "raw"
    d.mkdir(parents=True, exist_ok=True)
    return d


def tables_dir(cfg: dict) -> Path:
    d = results_dir(cfg) / "tables"
    d.mkdir(parents=True, exist_ok=True)
    return d


def all_models(cfg: dict, include_cost_only: bool = False) -> list[dict]:
    ms = list(cfg.get("models", []))
    if include_cost_only:
        ms += [dict(m, cost_only=True) for m in cfg.get("cost_only_models", [])]
    return ms


def get_model(cfg: dict, model_id: str) -> dict:
    for m in all_models(cfg, include_cost_only=True):
        if m["id"] == model_id:
            return m
    raise CheckFailed(f"model id {model_id!r} not in configs/experiment.yaml")


def model_path(m: dict) -> Path:
    return rpath(m["gguf"])


# --------------------------------------------------------------------------
# llama.cpp binaries
# --------------------------------------------------------------------------

def exe(cfg: dict, name: str) -> Path:
    """Path to a llama.cpp binary, e.g. exe(cfg, 'llama-server')."""
    d = rpath(cfg["paths"]["llama_cpp_bin"])
    p = d / (name + (".exe" if IS_WINDOWS else ""))
    check(p.exists(), f"llama.cpp binary not found: {p}")
    return p


def build_string(cfg: dict) -> str:
    """`llama-server --version` output, cached in results/raw/build.txt."""
    f = raw_dir(cfg) / "build.txt"
    if f.exists():
        return f.read_text(encoding="utf-8").strip()
    out = subprocess.run([str(exe(cfg, "llama-server")), "--version"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    s = (out.stdout + out.stderr).strip()
    f.write_text(s + "\n", encoding="utf-8")
    return s


# --------------------------------------------------------------------------
# Hashing, git, machine, sidecars
# --------------------------------------------------------------------------

def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    """SHA256 of a file. Cached by (path, size, mtime) in results/raw/sha256_cache.json."""
    path = Path(path).resolve()
    st = path.stat()
    cache_f = ROOT / "results" / "raw" / "sha256_cache.json"
    cache = json.loads(cache_f.read_text(encoding="utf-8")) if cache_f.exists() else {}
    key = f"{path}|{st.st_size}|{int(st.st_mtime)}"
    if key in cache:
        return cache[key]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    digest = h.hexdigest()
    cache[key] = digest
    cache_f.parent.mkdir(parents=True, exist_ok=True)
    cache_f.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return digest


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "scripts", "configs"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "") if out.returncode == 0 else "no-git"
    except FileNotFoundError:
        return "no-git"


_MACHINE: dict | None = None


def machine_info() -> dict:
    global _MACHINE
    if _MACHINE is not None:
        return _MACHINE
    info: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu": platform.processor(),
    }
    if IS_WINDOWS:
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor).Name; (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"],
                capture_output=True, text=True, timeout=30)
            lines = [l.strip() for l in out.stdout.splitlines() if l.strip()]
            if lines:
                info["cpu"] = lines[0]
            if len(lines) > 1:
                info["ram_bytes"] = int(lines[1])
        except Exception:
            pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        name, mem, drv = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
        info.update(gpu=name, gpu_mem_mib=int(mem), gpu_driver=drv)
    except Exception:
        info["gpu"] = None
    _MACHINE = info
    return info


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def run_meta(cfg: dict, **extra) -> dict:
    """Base metadata for a sidecar (PLAN.md section 12). Add run-specific keys via extra."""
    meta = {
        "time": now_iso(),
        "script": Path(sys.argv[0]).name,
        "argv": sys.argv,
        "git_commit": git_commit(),
        "machine": machine_info(),
        "seed": cfg.get("seed"),
    }
    try:
        meta["llama_cpp_build"] = build_string(cfg)
    except SystemExit:
        meta["llama_cpp_build"] = None
    meta.update(extra)
    return meta


def write_sidecar(output: Path, meta: dict) -> Path:
    """Write <output>.meta.json next to an output file."""
    output = Path(output)
    side = output.with_name(output.name + ".meta.json")
    side.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return side


def model_meta(m: dict) -> dict:
    p = model_path(m)
    return {"model_id": m["id"], "model_name": m.get("name"), "hf_repo": m.get("hf_repo"),
            "gguf": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
            "sha256": sha256_file(p) if p.exists() else None, "quant": m.get("quant")}


def should_skip(output: Path, force: bool, log: logging.Logger | None = None) -> bool:
    if Path(output).exists() and not force:
        (log or logging.getLogger()).info("exists, skipping (use --force): %s", output)
        return True
    return False


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------

def get_logger(name: str, cfg: dict | None = None) -> logging.Logger:
    """Logger writing to the console and results/raw/logs/<name>_<timestamp>.log."""
    cfg = cfg or load_config()
    logdir = raw_dir(cfg) / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    root = logging.getLogger()
    if not getattr(root, "_bbc_configured", False):
        root.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        fh = logging.FileHandler(logdir / f"{name}_{stamp}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(sh)
        root.addHandler(fh)
        root._bbc_configured = True  # type: ignore[attr-defined]
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    return logging.getLogger(name)


# --------------------------------------------------------------------------
# JSONL helpers
# --------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    n = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def eng_words(text: str) -> int:
    """English-equivalent words: whitespace-separated words (PLAN.md section 2)."""
    return len(text.split())


# --------------------------------------------------------------------------
# llama-server
# --------------------------------------------------------------------------

class LlamaServer:
    """Start llama-server for one (model, cache type), talk to it, stop it.

    Use as a context manager:

        with LlamaServer(cfg, model, kv="q4_0", ctx=8192, tag="smoke") as srv:
            srv.tokenize("hello")

    Fixed for every run (CLAUDE.md rule 4): -ngl 99, flash attention from the
    config, matched K/V types, one slot, no host-RAM prompt cache.
    """

    def __init__(self, cfg: dict, model: dict, kv: str, ctx: int, tag: str = "",
                 extra_args: list[str] | None = None, port: int | None = None):
        check(kv in cfg["kv_types"], f"cache type {kv!r} not in config kv_types")
        self.cfg, self.model, self.kv, self.ctx = cfg, model, kv, int(ctx)
        s = cfg["server"]
        self.host = s["host"]
        self.port = int(port or s["port"])
        self.base = f"http://{self.host}:{self.port}"
        self.timeout = float(s.get("ready_timeout_s", 300))
        logdir = raw_dir(cfg) / "server_logs"
        logdir.mkdir(parents=True, exist_ok=True)
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = logdir / f"{model['id']}_{kv}_c{self.ctx}_{tag or 'run'}_{stamp}.log"
        self.args = [
            str(exe(cfg, "llama-server")),
            "-m", str(model_path(model)),
            "-ngl", "99",
            "-fa", str(cfg["flash_attn"]),
            "-ctk", kv, "-ctv", kv,
            "-c", str(self.ctx),
            "-np", str(s["parallel_slots"]),
            "--cache-ram", str(s.get("cache_ram_mib", 0)),
            "--seed", str(cfg["seed"]),
            "-lv", str(s.get("log_verbosity", 4)),
            "--host", self.host, "--port", str(self.port),
        ] + list(extra_args or [])
        self.proc: subprocess.Popen | None = None
        self._logf = None
        self.session = requests.Session()

    # -- lifecycle ---------------------------------------------------------
    def command_line(self) -> str:
        return " ".join(shlex.quote(a) for a in self.args)

    def start(self) -> "LlamaServer":
        check(model_path(self.model).exists(), f"model file missing: {model_path(self.model)}")
        self._port_free_or_fail()
        log = logging.getLogger("server")
        log.info("starting: %s", self.command_line())
        self._logf = open(self.log_path, "w", encoding="utf-8", errors="replace")
        self._logf.write("# " + self.command_line() + "\n")
        self._logf.flush()
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if IS_WINDOWS else 0
        self.proc = subprocess.Popen(self.args, stdout=self._logf, stderr=subprocess.STDOUT,
                                     creationflags=flags)
        self._wait_ready()
        log.info("ready: %s (%s, ctx %d) log=%s", self.model["id"], self.kv, self.ctx, self.log_path.name)
        return self

    def _port_free_or_fail(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
            check(sk.connect_ex((self.host, self.port)) != 0,
                  f"port {self.port} already in use: another llama-server still running?")

    def _wait_ready(self) -> None:
        t0 = time.time()
        while time.time() - t0 < self.timeout:
            if self.proc.poll() is not None:
                self._close_log()
                tail = self.log_text()[-3000:]
                raise CheckFailed(f"llama-server exited with code {self.proc.returncode}. Log tail:\n{tail}")
            try:
                r = self.session.get(self.base + "/health", timeout=2)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    return
            except (requests.ConnectionError, requests.Timeout, ValueError):
                pass
            time.sleep(0.5)
        self.stop()
        raise CheckFailed(f"llama-server not ready after {self.timeout:.0f} s; see {self.log_path}")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=30)
        self._close_log()

    def _close_log(self) -> None:
        if self._logf and not self._logf.closed:
            self._logf.close()

    def __enter__(self) -> "LlamaServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- endpoints ---------------------------------------------------------
    def _post(self, path: str, payload: dict, timeout: float = 600) -> dict:
        r = self.session.post(self.base + path, json=payload, timeout=timeout)
        if r.status_code != 200:
            raise CheckFailed(f"POST {path} returned {r.status_code}: {r.text[:500]}")
        return r.json()

    def tokenize(self, text: str, add_special: bool = False, with_pieces: bool = False) -> list:
        return self._post("/tokenize", {"content": text, "add_special": add_special,
                                        "with_pieces": with_pieces})["tokens"]

    def n_tokens(self, text: str, add_special: bool = False) -> int:
        return len(self.tokenize(text, add_special=add_special))

    def apply_template(self, messages: list[dict]) -> str:
        return self._post("/apply-template", {"messages": messages})["prompt"]

    def completion(self, prompt: str, n_predict: int = 1, n_probs: int | None = None,
                   temperature: float | None = None, cache_prompt: bool = True, **kw) -> dict:
        s = self.cfg["server"]
        payload = {"prompt": prompt, "n_predict": n_predict,
                   "n_probs": s["n_probs"] if n_probs is None else n_probs,
                   "temperature": s["temperature"] if temperature is None else temperature,
                   "cache_prompt": cache_prompt, "seed": self.cfg["seed"]}
        payload.update(kw)
        return self._post("/completion", payload)

    def props(self) -> dict:
        r = self.session.get(self.base + "/props", timeout=10)
        return r.json() if r.status_code == 200 else {}

    # -- log ----------------------------------------------------------------
    def log_text(self) -> str:
        if self._logf and not self._logf.closed:
            self._logf.flush()
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def kv_info(self) -> dict:
        return parse_kv_log(self.log_text())

    def meta(self) -> dict:
        return {"command_line": self.command_line(), "server_log": str(self.log_path.relative_to(ROOT)),
                "kv_type_k": self.kv, "kv_type_v": self.kv, "ctx": self.ctx,
                "flash_attn": self.cfg["flash_attn"], "parallel_slots": self.cfg["server"]["parallel_slots"],
                "cache_ram_mib": self.cfg["server"].get("cache_ram_mib", 0),
                "env_LLAMA_ATTN_ROT_DISABLE": os.environ.get("LLAMA_ATTN_ROT_DISABLE"),
                "kv_log": parse_kv_log(self.log_text()) if self.log_path.exists() else None,
                **model_meta(self.model)}


_NUM = r"([0-9]+(?:\.[0-9]+)?)"


def parse_kv_log(text: str) -> dict:
    """Pull KV cache facts out of a llama-server (or llama-perplexity) startup log.

    Returns whatever it can find: K/V types and MiB, total KV MiB, n_swa,
    flash attention, n_ctx. Exp 0 checks these against the requested settings.
    The regexes are tolerant on purpose: the log format drifts between builds.
    """
    info: dict[str, Any] = {}
    m = re.search(r"K \((\w+)\):\s*" + _NUM + r"\s*MiB,\s*V \((\w+)\):\s*" + _NUM + r"\s*MiB", text)
    if m:
        info.update(k_type=m.group(1), k_mib=float(m.group(2)), v_type=m.group(3), v_mib=float(m.group(4)))
        info["kv_mib"] = info["k_mib"] + info["v_mib"]
    all_kv = re.findall(r"K \((\w+)\):\s*" + _NUM + r"\s*MiB,\s*V \((\w+)\):\s*" + _NUM + r"\s*MiB", text)
    if len(all_kv) > 1:
        info["kv_lines"] = [{"k_type": a, "k_mib": float(b), "v_type": c, "v_mib": float(d)} for a, b, c, d in all_kv]
    m = re.search(r"type_k\s*=\s*'?(\w+)'?.*?type_v\s*=\s*'?(\w+)'?", text)
    if m:
        info.setdefault("type_k", m.group(1))
        info.setdefault("type_v", m.group(2))
    m = re.search(r"KV buffer size\s*=\s*" + _NUM + r"\s*MiB", text)
    if m:
        info["kv_buffer_mib"] = float(m.group(1))
    # b12977 rotates K/V before quantizing them (quantized cache types only);
    # LLAMA_ATTN_ROT_DISABLE turns it off. Record what the log says.
    m = re.search(r"n_rot_k\s*=\s*(\d+)", text)
    if m:
        info["n_rot_k"] = int(m.group(1))
    m = re.search(r"n_rot_v\s*=\s*(\d+)", text)
    if m:
        info["n_rot_v"] = int(m.group(1))
    info["kv_rotation"] = "init_rotation" in text
    m = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU", text)
    if m:
        info["layers_on_gpu"], info["layers_total"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"n_swa\s*=\s*(\d+)", text)
    if m:
        info["n_swa"] = int(m.group(1))
    m = re.search(r"flash_attn\s*=\s*(\w+)", text)
    if m:
        info["flash_attn"] = m.group(1)
    m = re.search(r"n_ctx\s*=\s*(\d+)", text)
    if m:
        info["n_ctx"] = int(m.group(1))
    m = re.search(r"n_ctx_train\s*=\s*(\d+)", text)
    if m:
        info["n_ctx_train"] = int(m.group(1))
    return info


# --------------------------------------------------------------------------
# Prompts (PLAN.md section 5, Exp 3). 02_tokens.py and 06_belebele.py both use
# these, so token counts and task runs see exactly the same strings.
# --------------------------------------------------------------------------

LETTERS = "ABCD"
INSTR_SHORT = "Read the passage and answer the question. Choose one option."
REPLY_LINE = "Reply with only the letter of the correct option."


def _options_block(rec: dict) -> str:
    return "\n".join(f"({L}) {o}" for L, o in zip(LETTERS, rec["options"]))


def short_user_message(rec: dict) -> str:
    return (f"{INSTR_SHORT}\n\nPassage:\n{rec['passage']}\n\n"
            f"Question: {rec['question']}\n{_options_block(rec)}\n\n{REPLY_LINE}")


def long_prefix(passages: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Shared part of a long-condition message: the instruction and all articles.

    Returns the text and, for each article (1-based order), the (start, end)
    character offsets of its passage text inside the returned string.
    """
    n = len(passages)
    out = f"Below are {n} short articles. Read them and answer a question about one of them. Choose one option.\n\n"
    spans = []
    for i, p in enumerate(passages, start=1):
        out += f"[Article {i}]\n"
        spans.append((len(out), len(out) + len(p)))
        out += p + "\n\n"
    return out, spans


def long_suffix(rec: dict, article: int) -> str:
    return f"Question about Article {article}: {rec['question']}\n{_options_block(rec)}\n\n{REPLY_LINE}"


def long_user_message(prefix: str, rec: dict, article: int) -> str:
    return prefix + long_suffix(rec, article)


def chat_wrap_path(cfg: dict, model_id: str) -> Path:
    return rpath(cfg["paths"]["data_dir"]) / "prompts" / f"{model_id}_chat.json"


def load_chat_wrap(cfg: dict, model_id: str) -> dict:
    """The frozen chat wrapper written by 02_tokens.py: {'pre', 'post', 'prefill', ...}."""
    p = chat_wrap_path(cfg, model_id)
    check(p.exists(), f"{p} missing: run 02_tokens.py for {model_id} first")
    return json.loads(p.read_text(encoding="utf-8"))


def full_prompt(wrap: dict, user_message: str) -> str:
    """Chat-formatted prompt sent to /completion: pre + user + post + 'Answer: ('."""
    return wrap["pre"] + user_message + wrap["post"] + wrap["prefill"]


def top_logprobs(resp: dict) -> list[dict]:
    """[{'token', 'logprob'}, ...] for the first generated position of a /completion response."""
    cps = resp.get("completion_probabilities") or []
    check(len(cps) >= 1, f"no completion_probabilities in response: {str(resp)[:300]}")
    first = cps[0]
    if "top_logprobs" in first:
        return [{"token": t["token"], "logprob": float(t["logprob"])} for t in first["top_logprobs"]]
    if "probs" in first:   # older format: probabilities instead of log-probabilities
        return [{"token": t["tok_str"], "logprob": math.log(max(float(t["prob"]), 1e-45))} for t in first["probs"]]
    raise CheckFailed(f"unknown completion_probabilities format: {str(first)[:300]}")


def letter_of(token: str) -> str | None:
    """Map a token to A-D: strip spaces and brackets, upper-case (PLAN.md Exp 3 scoring step 4)."""
    t = token.strip().strip("()[]").strip().upper()
    return t if len(t) == 1 and t in LETTERS else None


def letter_scores(resp: dict) -> dict:
    """Letter log-probabilities (variants combined by log-sum-exp), prediction, margin, invalid flag.

    A response without completion_probabilities (the server drops them when the
    generated text ends inside an incomplete UTF-8 character) counts as invalid,
    with no_probs=True, as PLAN.md says for 'no letter appears'.
    """
    if not resp.get("completion_probabilities"):
        return {"letter_logprobs": {L: None for L in LETTERS}, "pred": None, "margin": None, "invalid": True,
                "no_probs": True}
    acc: dict[str, list[float]] = {L: [] for L in LETTERS}
    for t in top_logprobs(resp):
        L = letter_of(t["token"])
        if L:
            acc[L].append(t["logprob"])
    lp = {}
    for L, v in acc.items():
        if v:
            mx = max(v)
            lp[L] = mx + math.log(sum(math.exp(x - mx) for x in v))
        else:
            lp[L] = None
    present = sorted(((v, L) for L, v in lp.items() if v is not None), reverse=True)
    if not present:
        return {"letter_logprobs": lp, "pred": None, "margin": None, "invalid": True, "no_probs": False}
    margin = present[0][0] - present[1][0] if len(present) > 1 else None
    return {"letter_logprobs": lp, "pred": present[0][1], "margin": margin, "invalid": False, "no_probs": False}


# --------------------------------------------------------------------------
# GGUF metadata
# --------------------------------------------------------------------------

def gguf_metadata(path: Path) -> dict:
    """Scalar and string metadata of a GGUF file, plus vocab_size (length of the token list)."""
    from gguf import GGUFReader, GGUFValueType
    rd = GGUFReader(str(path), "r")
    meta: dict[str, Any] = {}
    for name, field in rd.fields.items():
        if name.startswith("GGUF."):
            continue
        try:
            if field.types and field.types[0] == GGUFValueType.ARRAY:
                if name == "tokenizer.ggml.tokens":
                    meta["vocab_size"] = len(field.data)
                continue
            if field.types and field.types[0] == GGUFValueType.STRING:
                meta[name] = bytes(field.parts[field.data[0]]).decode("utf-8", errors="replace")
            else:
                v = field.parts[field.data[0]]
                meta[name] = v.item() if hasattr(v, "item") and getattr(v, "size", 1) == 1 else v.tolist()
        except Exception:
            continue
    return meta


def nvidia_smi_used_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None
