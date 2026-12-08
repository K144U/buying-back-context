"""Exp 0 / Phase 0: check the environment.

Finds the llama.cpp binaries and prints their versions, lists CUDA devices,
runs nvidia-smi, checks the Python packages, and verifies each GGUF file's
SHA256 against configs/experiment.yaml.

Writes results/raw/env.json (+ sidecar) and results/raw/build.txt.
Stops on any failed check. --skip-models skips the GGUF checks (e.g. while
the downloads are still running).
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import subprocess

import common as C

BINARIES = ["llama-server", "llama-bench", "llama-perplexity"]
PACKAGES = ["requests", "numpy", "pandas", "scipy", "matplotlib", "pyyaml", "huggingface_hub", "gguf"]


def run(args: list[str], timeout: int = 120) -> str:
    out = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return (out.stdout + out.stderr).strip()


def version_line(text: str) -> str:
    """The 'version: ...' line; some binaries print device lines before it."""
    for line in text.splitlines():
        if line.strip().startswith("version:"):
            return line.strip()
    return text.splitlines()[0] if text else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-models", action="store_true", help="do not check GGUF files")
    ap.add_argument("--force", action="store_true", help="accepted for symmetry; this script always reruns")
    a = ap.parse_args()

    cfg = C.load_config()
    log = C.get_logger("00_check_env", cfg)
    env: dict = {"binaries": {}, "packages": {}, "models": {}}

    # llama.cpp binaries and build
    build_f = C.raw_dir(cfg) / "build.txt"
    for b in BINARIES:
        p = C.exe(cfg, b)
        v = run([str(p), "--version"])
        env["binaries"][b] = {"path": str(p.relative_to(C.ROOT)), "version": version_line(v), "raw": v}
        log.info("%s: %s", b, version_line(v))
    server_v = env["binaries"]["llama-server"]["raw"]
    versions = {b: env["binaries"][b]["version"] for b in BINARIES}
    C.check(len(set(versions.values())) == 1, f"llama.cpp binaries report different builds: {versions}")
    build_f.write_text(server_v + "\n", encoding="utf-8")
    C.check(f"build {cfg['paths']['llama_cpp_build'].lstrip('b')}" in server_v,
            f"build does not match config llama_cpp_build={cfg['paths']['llama_cpp_build']}: {server_v}")

    devs = run([str(C.exe(cfg, "llama-server")), "--list-devices"])
    env["cuda_devices"] = devs
    log.info("devices: %s", " | ".join(l.strip() for l in devs.splitlines() if "CUDA" in l))
    C.check("CUDA0" in devs, f"no CUDA device visible to llama.cpp:\n{devs}")

    # GPU
    env["nvidia_smi"] = run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                             "--format=csv"])
    env["machine"] = C.machine_info()
    log.info("GPU: %s", env["machine"].get("gpu"))

    # Python packages
    missing = []
    for pkg in PACKAGES:
        try:
            env["packages"][pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            missing.append(pkg)
    C.check(not missing, f"missing Python packages: {missing}")
    log.info("packages: %s", ", ".join(f"{k} {v}" for k, v in env["packages"].items()))

    # Models
    if not a.skip_models:
        for m in C.all_models(cfg, include_cost_only=True):
            p = C.model_path(m)
            C.check(p.exists(), f"{m['id']}: GGUF missing: {p}")
            sha = C.sha256_file(p)
            ok = sha == m.get("sha256")
            env["models"][m["id"]] = {"gguf": m["gguf"], "bytes": p.stat().st_size, "sha256": sha,
                                      "matches_config": ok}
            log.info("%s: %.2f GB sha256 %s %s", m["id"], p.stat().st_size / 1e9, sha[:12],
                     "OK" if ok else "MISMATCH")
            C.check(ok, f"{m['id']}: SHA256 {sha} does not match config {m.get('sha256')}")

    out = C.raw_dir(cfg) / "env.json"
    out.write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")
    C.write_sidecar(out, C.run_meta(cfg, skip_models=a.skip_models))
    log.info("all checks passed; wrote %s", out.relative_to(C.ROOT))


if __name__ == "__main__":
    main()
