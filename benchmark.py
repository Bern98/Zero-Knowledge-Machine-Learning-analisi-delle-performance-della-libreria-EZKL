#!/usr/bin/env python3
"""
EZKL benchmark v4 (correzioni e hardening della v3).

Cosa cambia rispetto alla v3 e perché (ogni punto corrisponde a un problema
osservato nei dati delle campagne precedenti o a un bug della v3):

 1. ORDINE INTERCALATO E CASUALE.  Le campagne precedenti eseguivano tutte le
    ripetizioni di una config prima di passare alla successiva: la deriva
    temporale (termica, carico, cache) risultava confusa con l'effetto della
    config (es. cifar_cnn: 86 s al run 1 di ogni config, 126 s al run 6).
    Ora, per ogni modello, si fa PREP di tutte le config, poi i round di
    misura: a ogni round le config sono eseguite in ordine casuale
    (--order-seed riproducibile).  Colonne: exec_seq, order_seed.
 2. DEVICE VERIFICABILE.  Il file «GPU» non provava l'uso della GPU (2 righe su
    182 con CUDA nei log).  Ora ogni riga ha device_log (CPU/GPU/vuoto, estratto
    dall'INIZIO dello stdout prima del troncamento), expected_device/device_ok
    (--expect-device), info GPU (nome, driver, memoria) e, se pynvml è
    installato, utilizzo GPU medio/max e memoria GPU di picco.
 3. UTILIZZO CPU MISURATO.  cpu_time_s (user+sys dei processi figli, da
    getrusage) e avg_cores = cpu_time_s / elapsed_seconds.
 4. RIGHE NON ESEGUITE ≠ MISURE.  Prima un prerequisito mancante produceva
    elapsed ≈ 2e-5 s e RAM = 0 come se fossero misure.  Ora elapsed_seconds e
    peak_ram_mb sono VUOTI quando il comando non è partito (executed = False).
 5. failure_class CORRETTA.  Nella v3 un verify «invalid/unconfirmed» o una
    post-condizione fallita con return_code 0 finiva in failure_class «none»
    pur con success = False.  Ora: verification_invalid, verification_unconfirmed,
    post_condition_failed, harness_error.  Le classi basate sul testo
    (overflow di righe, allocazione memoria) hanno precedenza su «panic»
    generico, che le inghiottiva.
 6. STDOUT/STDERR: testa + coda (la v3 teneva solo la coda e perdeva le righe
    iniziali, dove EZKL scrive il device).
 7. CPU REALE.  platform.processor() restituiva solo «x86_64»: ora il modello
    di CPU è letto da /proc/cpuinfo.  --pin-cpus fissa l'affinità.
 8. RUMORE DI SISTEMA.  loadavg a 1 min dopo un'operazione misura il carico
    generato dal benchmark stesso: rimosso per riga (resta quello iniziale).
    Prima di ogni ripetizione si campiona l'uso CPU di sistema (1 s) e, con
    --max-idle-cpu-pct, si attende che scenda sotto soglia (sys_cpu_pct_pre).
 9. WARM-UP DI DEFAULT (--no-warmup per disattivarlo): la prima ripetizione
    paga caricamento SRS/cache disco e viene scartata.
10. STATISTICHE PIÙ COMPLETE nel summary: media, dev.std, CV, q1/q3,
    drift_pct (mediana seconda metà vs prima metà dei run) e reliability_flags
    (low_n, high_cv, drift, device_mismatch).
11. SANITY CHECK DEI MODELLI: ID che differiscono solo per maiuscole/minuscole
    (MNIST_cnn / mnist_cnn) sono un errore; avviso se architecture dice CNN/
    ResNet ma l'ONNX non contiene Conv (caso mnist_cnn == mnist_mlp).
12. KILL DELL'INTERO PROCESS GROUP al timeout (nessun orfano che altera le
    misure successive); campionamento RAM adattivo.

13. UI A TERMINALE (stile benchmark EVM): intestazione con configurazione,
    passi ✓/✗ con tempi e dettaglio, una riga compatta per ripetizione, ETA per
    modello, tabella finale PASS/WARN/FAIL.  --verbose mostra i comandi,
    --no-color / NO_COLOR disattivano i colori.  Il CSV è invariato.

Limiti noti (da dichiarare nei risultati): il picco RAM è campionato (non è un
massimo esatto); l'overhead di avvio processo è incluso nei tempi; il tempo di
lettura dell'SRS è dentro setup/prove; una sola istanza di input per modello.

Esempi:
  python scripts/ezkl_benchmark_v4.py --only resnet20 --runs 10 --threads 8 --tag cpu
  python scripts/ezkl_benchmark_v4.py --only mnist_mlp --tag gpu --expect-device gpu
  python scripts/ezkl_benchmark_v4.py --only cifar_mlp --no-calibrate --logrows 17
  python scripts/ezkl_benchmark_v4.py --only squeezenet1_1 --config-index 1 --dry-run
  python scripts/ezkl_benchmark_v4.py --only yolov8n --prep-only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import re
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import onnx
import psutil
from onnx import numpy_helper

try:  # opzionale: metriche GPU
    import pynvml
except ImportError:  # pragma: no cover
    pynvml = None


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SRS_CACHE = RESULTS / "srs_cache"
DEFAULT_MANIFEST = ROOT / "configs" / "ezkl_models.json"

CONFIGS = [
    ("public", "fixed", "public"),
    ("private", "fixed", "public"),
    ("hashed", "fixed", "public"),
    ("private", "private", "public"),
    ("hashed", "hashed", "public"),
    ("private", "fixed", "private"),
    ("hashed", "fixed", "hashed"),
]

MEASURED_OPS = ["setup", "prove", "verify"]

FIELDS = [
    "timestamp_utc", "run_group_id", "tag", "phase", "run_id", "exec_seq",
    "order_seed", "is_warmup",
    "model_id", "model_file", "model_sha256", "duplicate_model_ids",
    "dataset", "architecture", "modality", "task", "input_shape",
    "input_dtype", "input_elements", "num_samples",
    "onnx_nodes", "onnx_op_counts",
    "onnx_initializer_elements", "onnx_sparse_initializer_elements",
    "manifest_num_parameters", "parameter_count_note", "num_layers",
    "macs", "flops", "config", "input_visibility", "param_visibility",
    "output_visibility", "initial_logrows", "effective_logrows",
    "calibration_enabled", "calibration_target", "max_logrows",
    "operation", "executed", "srs_cached", "elapsed_seconds", "peak_ram_mb",
    "cpu_time_s", "avg_cores", "gpu_util_mean", "gpu_util_max",
    "gpu_mem_peak_mb", "sys_cpu_pct_pre",
    "timed_out", "success", "failure_class", "verification_result",
    "return_code", "expected_device", "device_log", "device_ok",
    "acc_max_abs_err", "acc_mean_abs_err", "acc_rel_l2",
    "acc_argmax_match", "acc_note",
    "ezkl_version", "ezkl_binary_sha256", "ezkl_git_commit", "cpu",
    "logical_cpus", "total_ram_mb", "cpu_governor", "rayon_threads",
    "gpu_name", "gpu_driver", "gpu_mem_total_mb", "pinned_cpus",
    "loadavg_1m_start", "platform", "python_version",
    "icicle_backend_install_dir",
    "model_size_bytes", "input_size_bytes", "settings_size_bytes",
    "compiled_size_bytes", "witness_size_bytes", "srs_size_bytes",
    "pk_size_bytes", "vk_size_bytes", "proof_size_bytes",
    "verify_settings_size_bytes", "stdout", "stderr",
]

SUMMARY_FIELDS = [
    "model_id", "config", "operation", "effective_logrows", "n_ok",
    "n_failed", "median_s", "mean_s", "stdev_s", "cv", "min_s", "max_s",
    "q1_s", "q3_s", "drift_pct", "median_peak_ram_mb", "max_peak_ram_mb",
    "median_avg_cores", "median_gpu_util_mean", "median_gpu_mem_peak_mb",
    "device_mismatch_n", "first_failure_class", "reliability_flags",
]

LOW_N = 5
HIGH_CV = 0.10
DRIFT = 0.10



# --------------------------------------------------------------------- UI

def fmt_secs(sec):
    if sec is None or sec == "":
        return ""
    sec = float(sec)
    if sec < 1:
        return f"{sec * 1000:.0f}ms"
    if sec < 60:
        return f"{sec:.1f}s"
    if sec < 3600:
        return f"{int(sec // 60)}m{sec % 60:04.1f}s"
    return f"{int(sec // 3600)}h{int((sec % 3600) // 60):02d}m"


def fmt_ram(mb):
    try:
        mb = float(mb)
    except (TypeError, ValueError):
        return "-"
    return f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{mb:.0f} MB"


def fmt_int(value):
    try:
        return f"{int(round(float(value))):,}"
    except (TypeError, ValueError):
        return "-"


def pretty_cfg(label):
    m = re.fullmatch(r"input_(.+?)__params_(.+?)__output_(.+)", label)
    return f"in={m.group(1)} params={m.group(2)} out={m.group(3)}" if m else label


def cfg_short(label):
    m = re.fullmatch(r"input_(.+?)__params_(.+?)__output_(.+)", label)
    return f"{m.group(1)}/{m.group(2)}/{m.group(3)}" if m else label


class UI:
    def __init__(self):
        enc = (getattr(sys.stdout, "encoding", "") or "").lower()
        self.tty = sys.stdout.isatty()
        self.color = self.tty and not os.environ.get("NO_COLOR")
        self.ok, self.fail_sym, self.warn_sym = ("✓", "✗", "!") if "utf" in enc else ("OK", "XX", "!!")
        self.arrow = "▶" if "utf" in enc else ">"
        self.verbose = False

    def paint(self, code, value):
        return f"\033[{code}m{value}\033[0m" if self.color else value

    def bold(self, v): return self.paint("1", v)
    def dim(self, v): return self.paint("2", v)
    def red(self, v): return self.paint("31", v)
    def green(self, v): return self.paint("32", v)
    def yellow(self, v): return self.paint("33", v)
    def cyan(self, v): return self.paint("36", v)

    def line(self, value=""):
        print(value, flush=True)

    def kv(self, key, value):
        self.line(f"  {self.dim((key + ':').ljust(11))}{value}")

    def step(self, name, seconds=None, detail="", status="ok", width=19):
        sym, paint = {
            "ok": (self.ok, self.green),
            "fail": (self.fail_sym, self.red),
            "warn": (self.warn_sym, self.yellow),
            "skip": ("–", self.dim),
        }[status]
        timing = fmt_secs(seconds).rjust(7) if seconds not in (None, "") else " " * 7
        self.line(f"  {paint(sym)} {name.ljust(width)}{self.dim(timing)}  {detail}".rstrip())

    def fail(self, value):
        self.line(f"  {self.red(self.fail_sym)} {self.red(value)}")

    def warn(self, value):
        self.line(f"  {self.yellow(self.warn_sym)} {value}")

    def skip(self, value, hint=""):
        self.line(f"  {self.dim('–')} {self.dim(value)}")
        if hint:
            self.line(f"    {self.dim(hint)}")

    def tail(self, text, lines=8):
        rows = [r.rstrip() for r in (text or "").splitlines() if r.strip()][-lines:]
        for r in rows:
            self.line(f"    {self.dim('|')} {r[:200]}")


ui = UI()


def report_op(ctx, entry, cfg, op, run_id, phase, warmup, success, executed,
              elapsed, peak, failure, k, device, usage, stderr, stdout,
              srs_cached, extra):
    """Stampa l'esito di un'operazione. PREP: una riga per passo. MISURA:
    accumula e la riga compatta è stampata da print_rep()."""
    usage = usage or {}
    if phase == "measured":
        ctx["rep"][op] = {
            "success": success, "elapsed": elapsed if executed else None,
            "peak": peak if executed else None, "failure": failure,
            "cores": usage.get("avg_cores", ""), "device": device,
            "tail": (stderr or stdout) if not success else "",
        }
        return
    det = []
    if executed:
        det.append(fmt_ram(peak))
    if k not in ("", None):
        det.append(f"k={k}")
    if device:
        det.append(device)
    if srs_cached is True:
        det.append("SRS in cache")
    elif srs_cached is False and op == "get_srs":
        det.append("SRS scaricato")
    if op == "accuracy" and success:
        det = [f"rel_l2={fnum_fmt(extra.get('acc_rel_l2'))}",
               f"max_abs={fnum_fmt(extra.get('acc_max_abs_err'))}",
               f"argmax={'ok' if extra.get('acc_argmax_match') == 1 else 'diverso'}"]
    detail = self_dim(" · ".join(det))
    if success:
        ui.step(op, elapsed if executed else None, detail, "ok")
    elif op == "accuracy":
        ui.step(op, None, ui.dim(str(extra.get("acc_note", "non disponibile"))[:110]), "warn")
    else:
        ui.step(op, elapsed if executed else None, ui.red(failure), "fail")
        ui.tail(stderr or stdout)


def self_dim(text):
    return ui.dim(text) if text else ""


def fnum_fmt(x):
    try:
        return f"{float(x):.2e}"
    except (TypeError, ValueError):
        return "n/d"


def print_rep(ctx, cfg_label_, run_id, warm, width):
    rep = ctx["rep"]
    parts, status, tails, rams, cores, devs = [], "ok", [], [], "", ""
    for op in MEASURED_OPS:
        r = rep.get(op)
        if r is None:
            parts.append(ui.dim(f"{op} –"))
            continue
        if r["success"]:
            parts.append(f"{op} {fmt_secs(r['elapsed'])}")
            if r["peak"] is not None:
                rams.append(r["peak"])
        else:
            status = "fail"
            parts.append(ui.red(f"{op} FAILED") + ui.dim(f" ({r['failure']})"))
            tails.append(r["tail"])
        if r.get("cores") not in ("", None) and op == "prove":
            cores = f"{float(r['cores']):.1f} core"
        if r.get("device") and not devs:
            devs = r["device"]
    extra = [x for x in (fmt_ram(max(rams)) if rams else "", cores, devs) if x]
    detail = " · ".join(parts) + ("   " + ui.dim(" · ".join(extra)) if extra else "")
    if warm and status == "ok":
        detail += ui.dim("   (warm-up, scartato)")
    ui.step(cfg_short(cfg_label_), None, detail, status, width=width)
    for t in tails:
        ui.tail(t)


def print_summary(summary_rows, prep_fail, elapsed):
    """Tabella finale per (modello, config) con stato PASS/WARN/FAIL."""
    groups = {}
    for r in summary_rows:
        groups.setdefault((r["model_id"], r["config"]), {})[r["operation"]] = r
    table = []
    for (model, config), ops in groups.items():
        def med(op):
            v = ops.get(op, {}).get("median_s", "")
            return fmt_secs(v) if v != "" else "-"
        n_ok = min((o["n_ok"] for o in ops.values()), default=0)
        n_bad = max((o["n_failed"] for o in ops.values()), default=0)
        flags = sorted({f for o in ops.values() for f in o["reliability_flags"].split(";") if f})
        if n_ok == 0:
            status = "FAIL"
        elif n_bad or flags:
            status = "WARN"
        else:
            status = "PASS"
        prove = ops.get("prove", {})
        table.append([model, cfg_short(config), f"{n_ok}/{n_ok + n_bad}", med("setup"),
                      med("prove"), med("verify"),
                      fmt_ram(prove.get("median_peak_ram_mb", "")) if prove.get("median_peak_ram_mb", "") != "" else "-",
                      (f"{prove.get('median_avg_cores')}" if prove.get("median_avg_cores", "") != "" else "-"),
                      status, ",".join(flags) or "-"])
    for model, config, why in prep_fail:
        table.append([model, cfg_short(config), "0/0", "-", "-", "-", "-", "-", "FAIL", why])
    if not table:
        return
    headers = ["Model", "Config", "Run ok", "Setup", "Prove", "Verify", "Prove RAM",
               "Cores", "Status", "Note/flags"]
    widths = [max(len(h), *(len(r[i]) for r in table)) for i, h in enumerate(headers)]
    numeric = {2, 3, 4, 5, 6, 7}

    def render(row):
        return "  " + "  ".join(v.rjust(widths[i]) if i in numeric else v.ljust(widths[i])
                                for i, v in enumerate(row))

    ui.line()
    ui.line(ui.bold("Summary") + ui.dim("   (mediane dei run riusciti; Config = input/params/output)"))
    ui.line(ui.dim(render(headers)))
    ui.line(ui.dim("  " + "  ".join("-" * w for w in widths)))
    for row in table:
        line = render(row)
        col = {"PASS": ui.green, "WARN": ui.yellow, "FAIL": ui.red}[row[8]]
        ui.line(line.replace(row[8], col(row[8]), 1))
    counts = {k: sum(1 for r in table if r[8] == k) for k in ("PASS", "WARN", "FAIL")}
    ui.line()
    ui.line(f"  {ui.green(str(counts['PASS']) + ' passed')}, "
            f"{ui.yellow(str(counts['WARN']) + ' warnings')}, "
            f"{ui.red(str(counts['FAIL']) + ' failed')} in {fmt_secs(elapsed)}")
    ui.line(ui.dim("  Flags: low_n (<5 run) · high_cv (CV>10%) · drift (>10% tra prima e seconda metà) · "
                   "device_mismatch. Dettagli in *_summary.csv"))


# ----------------------------------------------------------------- helpers

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def slug(value):
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value)).strip("_").lower()


def config_label(cfg):
    return f"input_{cfg[0]}__params_{cfg[1]}__output_{cfg[2]}"


def size_bytes(path):
    try:
        return path.stat().st_size if path and path.is_file() else ""
    except OSError:
        return ""


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clip_output(text, head=1000, tail=4000):
    if len(text) <= head + tail:
        return text
    return text[:head] + "\n[...troncato...]\n" + text[-tail:]


def detect_device(text):
    """Device dichiarato da EZKL/ICICLE; estratto PRIMA di ogni troncamento."""
    if "ICICLE GPU" in text or "device CUDA" in text:
        return "GPU"
    if "device CPU" in text:
        return "CPU"
    return ""


def inspect_onnx(path):
    """Initializer counts, operator histogram, node count, input elements."""
    model = onnx.load(str(path), load_external_data=True)
    dense = sum(int(numpy_helper.to_array(t).size) for t in model.graph.initializer)
    sparse = sum(
        int(numpy_helper.to_array(sp.values).size)
        for sp in model.graph.sparse_initializer
    )
    ops = Counter(n.op_type for n in model.graph.node)
    init_names = {t.name for t in model.graph.initializer}
    in_elems = 0
    for inp in model.graph.input:
        if inp.name in init_names:
            continue
        n = 1
        for d in inp.type.tensor_type.shape.dim:
            n *= d.dim_value if d.dim_value > 0 else 1
        in_elems += n
    return {
        "dense": dense, "sparse": sparse,
        "nodes": len(model.graph.node),
        "ops": dict(ops),
        "op_counts": json.dumps(dict(sorted(ops.items())), ensure_ascii=False),
        "input_elements": in_elems,
    }


def load_manifest(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("Manifest must contain a non-empty 'models' list.")
    return models


def resolve_path(raw, fallback=None):
    if raw:
        p = Path(raw).expanduser()
        return (p if p.is_absolute() else ROOT / p).resolve()
    return fallback


def resolve_model(entry):
    path = resolve_path(entry.get("model"))
    if not path:
        raise ValueError(f"Model {entry.get('id')} has no 'model' field.")
    return path


def resolve_input(entry):
    fallback = ROOT / "data" / "inputs" / slug(entry["id"]) / "test_input.json"
    return resolve_path(entry.get("input"), fallback)


def cpu_governor():
    try:
        return Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        return ""


def cpu_model():
    """Modello reale della CPU (platform.processor() dà spesso solo 'x86_64')."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name", "hardware", "cpu model")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def parse_cpu_list(spec):
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def gpu_info():
    """(name, driver, total_mb) della prima GPU, via nvidia-smi; '' se assente."""
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if p.returncode == 0 and p.stdout.strip():
            name, drv, mem = [x.strip() for x in p.stdout.splitlines()[0].split(",")]
            return name, drv, mem
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "", "", ""


def host_info(threads, pinned):
    vm = psutil.virtual_memory()
    gname, gdrv, gmem = gpu_info()
    la = os.getloadavg()[0] if hasattr(os, "getloadavg") else ""
    return {
        "cpu": cpu_model(),
        "logical_cpus": psutil.cpu_count(logical=True) or "",
        "total_ram_mb": round(vm.total / (1024 ** 2), 1),
        "cpu_governor": cpu_governor(),
        "rayon_threads": threads if threads else "default",
        "gpu_name": gname, "gpu_driver": gdrv, "gpu_mem_total_mb": gmem,
        "pinned_cpus": pinned or "",
        "loadavg_1m_start": round(la, 2) if la != "" else "",
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "icicle_backend_install_dir": os.environ.get("ICICLE_BACKEND_INSTALL_DIR", ""),
    }


def git_commit():
    try:
        p = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        return p.stdout.strip() if p.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def ezkl_version(exe):
    try:
        p = subprocess.run(
            [exe, "--version"], capture_output=True, text=True,
            timeout=20, check=False,
        )
        return (p.stdout.strip() or p.stderr.strip() or "unknown")
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Cannot obtain EZKL version: {exc}") from exc


# ------------------------------------------------------------ monitoraggio

class GpuMonitor:
    """Utilizzo e memoria GPU via pynvml (opzionale)."""

    def __init__(self):
        self.handles = []
        if pynvml is None:
            return
        try:
            pynvml.nvmlInit()
            self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i)
                            for i in range(pynvml.nvmlDeviceGetCount())]
        except Exception:  # noqa: BLE001
            self.handles = []

    @property
    def available(self):
        return bool(self.handles)

    def sample(self):
        util, mem = 0.0, 0.0
        for h in self.handles:
            try:
                util = max(util, float(pynvml.nvmlDeviceGetUtilizationRates(h).gpu))
                mem += pynvml.nvmlDeviceGetMemoryInfo(h).used / (1024 ** 2)
            except Exception:  # noqa: BLE001
                pass
        return util, mem


def tree_rss_mb(pid):
    total = 0
    try:
        root = psutil.Process(pid)
        for proc in [root] + root.children(recursive=True):
            try:
                total += proc.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return total / (1024 ** 2)


def kill_group(proc):
    """Uccide l'intero process group (il comando è lanciato in una nuova sessione)."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def run_monitored(command, cwd, env, timeout, gpu, sample_interval=0.05):
    peak = 0.0
    timed_out = False
    gpu_utils = []
    gpu_mem_base = gpu.sample()[1] if gpu.available else 0.0
    gpu_mem_peak = 0.0
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.perf_counter()
    with subprocess.Popen(
        command, cwd=cwd, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, errors="replace",
        start_new_session=True,
    ) as proc:
        while True:
            peak = max(peak, tree_rss_mb(proc.pid))
            if gpu.available:
                u, m = gpu.sample()
                gpu_utils.append(u)
                gpu_mem_peak = max(gpu_mem_peak, m - gpu_mem_base)
            # campionamento adattivo: fitto all'inizio, più rado per run lunghi
            interval = sample_interval if (time.perf_counter() - start) < 5 else 0.25
            try:
                stdout, stderr = proc.communicate(timeout=interval)
                break
            except subprocess.TimeoutExpired:
                if timeout and (time.perf_counter() - start) > timeout:
                    kill_group(proc)
                    timed_out = True
                    stdout, stderr = proc.communicate()
                    break
    elapsed = time.perf_counter() - start
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
    return {
        "stdout": stdout or "", "stderr": stderr or "",
        "return_code": proc.returncode,
        "peak_ram_mb": round(peak, 2),
        "elapsed_seconds": round(elapsed, 6),
        "timed_out": timed_out,
        "cpu_time_s": round(cpu_s, 4),
        "avg_cores": round(cpu_s / elapsed, 3) if elapsed > 0 else "",
        "gpu_util_mean": round(statistics.mean(gpu_utils), 1) if gpu_utils else "",
        "gpu_util_max": round(max(gpu_utils), 1) if gpu_utils else "",
        "gpu_mem_peak_mb": round(gpu_mem_peak, 1) if gpu_utils else "",
    }


def system_cpu_pct(seconds=1.0):
    """Uso CPU di sistema in un intervallo di quiete tra due ripetizioni."""
    try:
        return round(psutil.cpu_percent(interval=seconds), 1)
    except Exception:  # noqa: BLE001
        return ""


def wait_idle(threshold, max_wait=300):
    """Campiona l'uso CPU di sistema; attende finché <= soglia (o max_wait)."""
    t0 = time.perf_counter()
    pct = system_cpu_pct()
    while threshold is not None and pct != "" and pct > threshold:
        if time.perf_counter() - t0 > max_wait:
            ui.warn(f"sistema non idle dopo {max_wait}s (cpu {pct}%); procedo.")
            break
        time.sleep(5)
        pct = system_cpu_pct()
    return pct


# ------------------------------------------------------------ classificazione

CAPACITY_TOKENS = ("usable_rows", "row overflow", "not enough rows", "capacity",
                   "number of rows", "col-overflow", "column overflow")
MEMORY_TOKENS = ("out of memory", "memory allocation", "allocerror",
                 "cannot allocate memory")


def classify_failure(op, return_code, stdout, stderr, timed_out,
                     executed=True, verification="", exc_kind=""):
    """Classe di fallimento. Mai 'none' se success è False (bug della v3)."""
    if timed_out:
        return "timeout"
    if not executed:
        return "missing_file_or_artifact" if exc_kind == "FileNotFoundError" else "harness_error"
    text = (stdout + "\n" + stderr).lower()
    if return_code == 0:
        if verification == "invalid":
            return "verification_invalid"
        if verification in ("unconfirmed", "command_failed"):
            return "verification_unconfirmed"
        return "post_condition_failed"
    if return_code == -9 or "sigkill" in text or "killed" in text:
        return "sigkill_possible_oom"
    if any(x in text for x in MEMORY_TOKENS):
        return "memory_allocation_failure"
    if any(x in text for x in CAPACITY_TOKENS):
        return "circuit_capacity_or_row_overflow"
    if return_code == -6 or "panicked" in text or "panic" in text:
        return "rust_panic"
    if op == "get_srs" and any(x in text for x in (
        "connection", "dns", "timed out", "timeout", "download", "http",
    )):
        return "srs_or_network_failure"
    if "no such file" in text or "not found" in text:
        return "missing_file_or_artifact"
    if any(x in text for x in (
        "assertion failed", "dimension", "shape mismatch",
        "unsupported operator", "unsupported op",
    )):
        return "onnx_model_or_shape_incompatibility"
    return "other_nonzero_exit"


def require_file(path, label):
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def read_effective_logrows(settings_path, fallback):
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        return settings.get("run_args", {}).get("logrows", fallback)
    except (OSError, ValueError, TypeError):
        return fallback


def srs_path_for(k):
    return SRS_CACHE / f"kzg{k}.srs"


def refresh_srs_path(p, fallback_k):
    k = read_effective_logrows(p["settings"], fallback_k)
    p["srs"] = srs_path_for(k)
    p["k"] = k


# ------------------------------------------------------------------- paths

def make_paths(folder, model, input_file, default_k, mkdirs=True):
    ezkl_dir = folder / "ezkl"
    prover_dir = folder / "prover"
    verifier_dir = folder / "verifier"
    if mkdirs:
        for d in (ezkl_dir, prover_dir, verifier_dir):
            d.mkdir(parents=True, exist_ok=True)
        SRS_CACHE.mkdir(parents=True, exist_ok=True)
    return {
        "folder": folder, "logdir": ezkl_dir, "model": model,
        "input": input_file, "settings": ezkl_dir / "settings.json",
        "compiled": ezkl_dir / "model.compiled",
        "witness": ezkl_dir / "witness.json",
        "srs": srs_path_for(default_k), "k": default_k,
        "pk": prover_dir / "pk.key", "vk": verifier_dir / "vk.key",
        "proof": verifier_dir / "proof.json",
        "verify_settings": verifier_dir / "settings.json",
    }


def make_run_paths(prep, run_folder, copy_settings=True):
    """Percorsi per-ripetizione: condivide model/settings/compiled/witness/srs
    con la fase prep, isola pk/vk/proof."""
    p = dict(prep)
    prover_dir = run_folder / "prover"
    verifier_dir = run_folder / "verifier"
    logdir = run_folder / "ezkl"
    p.update({
        "folder": run_folder, "logdir": logdir,
        "pk": prover_dir / "pk.key", "vk": verifier_dir / "vk.key",
        "proof": verifier_dir / "proof.json",
        "verify_settings": verifier_dir / "settings.json",
    })
    if copy_settings:
        for d in (prover_dir, verifier_dir, logdir):
            d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(prep["settings"], p["verify_settings"])
    return p


# ---------------------------------------------------------------- commands

def command_for(op, exe, p, cfg, args):
    iv, pv, ov = cfg
    base = [exe]
    if op == "gen_settings":
        return base + [
            "gen-settings", "-M", str(p["model"]), "-O", str(p["settings"]),
            "-K", str(args.logrows), "--input-visibility", iv,
            "--param-visibility", pv, "--output-visibility", ov,
        ]
    if op == "calibrate_settings":
        cmd = base + [
            "calibrate-settings", "-M", str(p["model"]),
            "-D", str(p["input"]), "--settings-path", str(p["settings"]),
            "--target", args.calibration_target,
        ]
        if args.max_logrows is not None:
            cmd += ["--max-logrows", str(args.max_logrows)]
        return cmd
    if op == "compile_circuit":
        return base + [
            "compile-circuit", "-M", str(p["model"]),
            "--settings-path", str(p["settings"]),
            "--compiled-circuit", str(p["compiled"]),
        ]
    if op == "gen_witness":
        return base + [
            "gen-witness", "-M", str(p["compiled"]),
            "-D", "@" + str(p["input"]), "-O", str(p["witness"]),
        ]
    if op == "mock":
        return base + ["mock", "-M", str(p["compiled"]), "-W", str(p["witness"])]
    if op == "get_srs":
        # Verificare i flag con `ezkl get-srs --help` per la propria versione.
        return base + [
            "get-srs", "--settings-path", str(p["settings"]),
            "--srs-path", str(p["srs"]),
        ]
    if op == "setup":
        return base + [
            "setup", "-M", str(p["compiled"]),
            "--pk-path", str(p["pk"]), "--vk-path", str(p["vk"]),
            "--srs-path", str(p["srs"]),
        ]
    if op == "prove":
        return base + [
            "prove", "-M", str(p["compiled"]), "--pk-path", str(p["pk"]),
            "--proof-path", str(p["proof"]), "-W", str(p["witness"]),
            "--srs-path", str(p["srs"]),
        ]
    if op == "verify":
        return base + [
            "verify", "--proof-path", str(p["proof"]),
            "--settings-path", str(p["verify_settings"]),
            "--vk-path", str(p["vk"]), "--srs-path", str(p["srs"]),
        ]
    raise ValueError(f"Unknown operation: {op}")


def prerequisites(op, p):
    if op in ("gen_settings", "calibrate_settings", "compile_circuit"):
        require_file(p["model"], "ONNX model")
    if op == "calibrate_settings":
        require_file(p["settings"], "Initial settings")
        require_file(p["input"], "Calibration input")
    elif op == "compile_circuit":
        require_file(p["settings"], "Settings")
    elif op == "gen_witness":
        require_file(p["compiled"], "Compiled circuit")
        require_file(p["input"], "Input JSON")
        json.loads(p["input"].read_text(encoding="utf-8"))
    elif op == "mock":
        require_file(p["compiled"], "Compiled circuit")
        require_file(p["witness"], "Witness")
    elif op == "get_srs":
        require_file(p["settings"], "Settings (needed to know logrows)")
    elif op == "setup":
        require_file(p["compiled"], "Compiled circuit")
        require_file(p["srs"], "SRS")
    elif op == "prove":
        require_file(p["compiled"], "Compiled circuit")
        require_file(p["witness"], "Witness")
        require_file(p["pk"], "Proving key")
        require_file(p["srs"], "SRS")
    elif op == "verify":
        require_file(p["proof"], "Proof")
        require_file(p["verify_settings"], "Verifier settings")
        require_file(p["vk"], "Verification key")
        require_file(p["srs"], "SRS")


# ---------------------------------------------------------------- accuracy

def evaluate_accuracy(model_path, input_path, witness_path):
    """Confronta gli output riscalati di EZKL con onnxruntime (float).

    Best effort: il layout del witness (pretty_elements.rescaled_outputs)
    dipende dalla versione. Un fallimento è registrato, mai fatale.
    """
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        return {"acc_note": "numpy_or_onnxruntime_missing"}
    try:
        data = json.loads(input_path.read_text(encoding="utf-8"))
        arrays = data["input_data"]
        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        feeds = {}
        for meta, arr in zip(sess.get_inputs(), arrays):
            shape = [d if isinstance(d, int) and d > 0 else 1 for d in meta.shape]
            if "int64" in meta.type:
                dtype = np.int64
            elif "int32" in meta.type:
                dtype = np.int32
            else:
                dtype = np.float32
            feeds[meta.name] = np.asarray(arr, dtype=dtype).reshape(shape)
        outs = sess.run(None, feeds)
        ref = np.concatenate([o.astype(np.float64).ravel() for o in outs])
        wit = json.loads(witness_path.read_text(encoding="utf-8"))
        resc = wit["pretty_elements"]["rescaled_outputs"]
        got = np.array([float(x) for out in resc for x in out], dtype=np.float64)
    except Exception as exc:  # noqa: BLE001 - registrato, non fatale
        return {"acc_note": f"{type(exc).__name__}: {exc}"[:300]}
    if ref.size != got.size:
        return {"acc_note": f"size_mismatch ref={ref.size} ezkl={got.size}"}
    err = np.abs(ref - got)
    denom = float(np.linalg.norm(ref))
    return {
        "acc_max_abs_err": float(err.max()),
        "acc_mean_abs_err": float(err.mean()),
        "acc_rel_l2": float(np.linalg.norm(ref - got) / denom) if denom > 0 else "",
        "acc_argmax_match": int(ref.argmax() == got.argmax()),
        "acc_note": "argmax_match meaningful only for classifiers",
    }


# --------------------------------------------------------------------- csv

def check_csv_schema(path):
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", newline="", encoding="utf-8") as f:
            if next(csv.reader(f), []) != FIELDS:
                raise ValueError(
                    f"CSV schema mismatch: {path}. Choose a new file with --csv."
                )


def csv_append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def emit(ctx, entry, cfg, p, op, run_id, phase, warmup, model_meta, *,
         success, rc, elapsed, peak, stdout, stderr, failure, verification,
         srs_cached, timed_out, command, executed=True, usage=None, extra=None):
    args = ctx["args"]
    effective_k = read_effective_logrows(p["settings"], args.logrows)
    ctx["seq"] += 1
    device = detect_device(stdout + "\n" + stderr)
    expected = args.expect_device.upper() if args.expect_device else ""
    device_ok = "" if not (expected and device) else int(device == expected)
    if device_ok == 0 and not ctx["device_warned"]:
        ctx["device_warned"] = True
        ui.warn(f"device atteso {expected} ma i log dichiarano {device} "
              f"({entry['id']} {op}). Le misure NON sono del device richiesto.")
    usage = usage or {}
    row = {
        "timestamp_utc": utc_now(), "run_group_id": ctx["group"],
        "tag": args.tag, "phase": phase, "run_id": run_id,
        "exec_seq": ctx["seq"], "order_seed": args.order_seed,
        "is_warmup": warmup, "model_id": entry["id"],
        "model_file": p["model"].name, **model_meta,
        "dataset": entry.get("dataset", ""),
        "architecture": entry.get("architecture", ""),
        "modality": entry.get("modality", ""), "task": entry.get("task", ""),
        "input_shape": json.dumps(entry.get("input_shape", ""), ensure_ascii=False),
        "input_dtype": entry.get("input_dtype", ""),
        "num_samples": entry.get("num_samples", ""),
        "manifest_num_parameters": entry.get("num_parameters", ""),
        "parameter_count_note": "ONNX initializers include constants; not guaranteed trainable",
        "num_layers": entry.get("num_layers", ""), "macs": entry.get("macs", ""),
        "flops": entry.get("flops", ""), "config": config_label(cfg),
        "input_visibility": cfg[0], "param_visibility": cfg[1],
        "output_visibility": cfg[2], "initial_logrows": args.logrows,
        "effective_logrows": effective_k,
        "calibration_enabled": args.calibrate,
        "calibration_target": args.calibration_target if args.calibrate else "",
        "max_logrows": args.max_logrows if args.max_logrows is not None else "",
        "operation": op, "executed": executed, "srs_cached": srs_cached,
        # un comando non partito NON è una misura: campi vuoti, non 0
        "elapsed_seconds": elapsed if executed else "",
        "peak_ram_mb": peak if executed else "",
        "cpu_time_s": usage.get("cpu_time_s", ""), "avg_cores": usage.get("avg_cores", ""),
        "gpu_util_mean": usage.get("gpu_util_mean", ""),
        "gpu_util_max": usage.get("gpu_util_max", ""),
        "gpu_mem_peak_mb": usage.get("gpu_mem_peak_mb", ""),
        "sys_cpu_pct_pre": ctx.get("sys_cpu_pct_pre", ""),
        "timed_out": timed_out, "success": success,
        "failure_class": failure, "verification_result": verification,
        "return_code": rc if executed else "",
        "expected_device": expected, "device_log": device, "device_ok": device_ok,
        "ezkl_version": ctx["version"],
        "ezkl_binary_sha256": ctx["binary_sha"], "ezkl_git_commit": ctx["commit"],
        **ctx["host"],
        "model_size_bytes": size_bytes(p["model"]),
        "input_size_bytes": size_bytes(p["input"]),
        "settings_size_bytes": size_bytes(p["settings"]),
        "compiled_size_bytes": size_bytes(p["compiled"]),
        "witness_size_bytes": size_bytes(p["witness"]),
        "srs_size_bytes": size_bytes(p["srs"]),
        "pk_size_bytes": size_bytes(p["pk"]), "vk_size_bytes": size_bytes(p["vk"]),
        "proof_size_bytes": size_bytes(p["proof"]),
        "verify_settings_size_bytes": size_bytes(p["verify_settings"]),
        "stdout": clip_output(stdout), "stderr": clip_output(stderr),
    }
    if extra:
        row.update(extra)

    log = dict(row)
    log.update({
        "command": command, "model_path": str(p["model"]),
        "input_path": str(p["input"]), "srs_path": str(p["srs"]),
        "artifact_dir": str(p["folder"]),
    })
    p["logdir"].mkdir(parents=True, exist_ok=True)
    log_path = p["logdir"] / f"{op}_run_{run_id:03d}.json"
    log_path.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_append(ctx["csv_path"], row)
    ctx["rows"].append(row)

    report_op(ctx, entry, cfg, op, run_id, phase, warmup, success, executed,
              elapsed, peak, failure, effective_k, device, usage, stderr, stdout,
              srs_cached, extra or {})


# --------------------------------------------------------------- operation

def run_operation(op, ctx, entry, cfg, p, run_id, phase, warmup, model_meta):
    args = ctx["args"]
    stdout = stderr = ""
    command = []
    rc = -1
    peak = 0.0
    elapsed = 0.0
    timed_out = False
    verification = "not_applicable"
    success = False
    srs_cached = ""
    executed = False
    exc_kind = ""
    usage = {}
    t0 = time.perf_counter()

    try:
        prerequisites(op, p)
        command = command_for(op, ctx["exe"], p, cfg, args)

        if op == "get_srs" and p["srs"].is_file() and p["srs"].stat().st_size > 0:
            srs_cached = True
            stdout = f"SRS cache hit: {p['srs']}"
            # cache hit: nessun comando eseguito (executed=False => elapsed/RAM
            # vuoti nel CSV), ma l'operazione è riuscita
            rc, elapsed, peak, success, executed = 0, 0.0, 0.0, True, False
        else:
            if op == "get_srs":
                srs_cached = False
            if ui.verbose:
                ui.line(ui.dim("    $ " + " ".join(command)))
            r = run_monitored(command, ROOT, ctx["env"], args.timeout, ctx["gpu"])
            executed = True
            stdout, stderr = r["stdout"], r["stderr"]
            rc, peak, elapsed = r["return_code"], r["peak_ram_mb"], r["elapsed_seconds"]
            timed_out = r["timed_out"]
            usage = {k: r[k] for k in ("cpu_time_s", "avg_cores", "gpu_util_mean",
                                       "gpu_util_max", "gpu_mem_peak_mb")}
            success = rc == 0 and not timed_out

        if success:
            if op == "gen_settings":
                require_file(p["settings"], "Generated settings")
            elif op == "calibrate_settings":
                require_file(p["settings"], "Calibrated settings")
            elif op == "gen_witness":
                require_file(p["witness"], "Generated witness")
            elif op == "get_srs":
                require_file(p["srs"], "Downloaded SRS")
            elif op == "setup":
                require_file(p["pk"], "Generated proving key")
                require_file(p["vk"], "Generated verification key")
            elif op == "prove":
                require_file(p["proof"], "Generated proof")

        if op == "verify" and executed:
            output = (stdout + "\n" + stderr).lower()
            if timed_out or rc != 0:
                verification, success = "command_failed", False
            elif "verified: true" in output:
                verification, success = "verified", True
            elif "verified: false" in output:
                verification, success = "invalid", False
            else:
                verification, success = "unconfirmed", False
                stderr += "\nVerification output did not contain a recognized result."

        # Settings del verifier = settings finali (dopo la calibrazione, se attiva).
        if success and (
            (op == "gen_settings" and not args.calibrate)
            or op == "calibrate_settings"
        ):
            p["verify_settings"].parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p["settings"], p["verify_settings"])

    except Exception as exc:  # noqa: BLE001
        exc_kind = type(exc).__name__
        stderr = (stderr + "\n" if stderr else "") + f"{exc_kind}: {exc}"
        success = False
        if not executed:
            elapsed = round(time.perf_counter() - t0, 6)  # solo per il log, non è una misura

    failure = "none" if success else classify_failure(
        op, rc, stdout, stderr, timed_out, executed=executed,
        verification=verification, exc_kind=exc_kind)
    emit(ctx, entry, cfg, p, op, run_id, phase, warmup, model_meta,
         success=success, rc=rc, elapsed=elapsed, peak=peak, stdout=stdout,
         stderr=stderr, failure=failure, verification=verification,
         srs_cached=srs_cached, timed_out=timed_out, command=command,
         executed=executed, usage=usage)
    return success


def run_accuracy(ctx, entry, cfg, p, model_meta):
    t0 = time.perf_counter()
    extra = evaluate_accuracy(p["model"], p["input"], p["witness"])
    elapsed = round(time.perf_counter() - t0, 6)
    ok = "acc_max_abs_err" in extra
    emit(ctx, entry, cfg, p, "accuracy", 0, "prep", False, model_meta,
         success=ok, rc=0 if ok else -1, elapsed=elapsed, peak=0.0,
         stdout="", stderr="" if ok else extra.get("acc_note", ""),
         failure="none" if ok else "accuracy_unavailable",
         verification="not_applicable", srs_cached="", timed_out=False,
         command=[], executed=ok, extra=extra)


def cleanup_run(p):
    for key in ("pk", "vk", "proof"):
        try:
            if p[key].is_file():
                p[key].unlink()
        except OSError:
            pass


# ----------------------------------------------------------------- summary

def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def write_summary(rows, path):
    """Scrive il summary CSV e restituisce le righe."""
    groups = {}
    for r in rows:
        if r["phase"] != "measured" or r["is_warmup"]:
            continue
        groups.setdefault((r["model_id"], r["config"], r["operation"]), []).append(r)
    out = []
    for (model_id, config, op), rs in sorted(groups.items()):
        ok = sorted((r for r in rs if r["success"]), key=lambda r: r["run_id"])
        bad = [r for r in rs if not r["success"]]
        series = [float(r["elapsed_seconds"]) for r in ok]          # in ordine di run
        times = sorted(series)
        rams = [float(r["peak_ram_mb"]) for r in ok]
        if len(times) >= 2:
            q = statistics.quantiles(times, n=4, method="inclusive")
            q1, q3 = q[0], q[2]
            sd = statistics.stdev(times)
        else:
            q1 = q3 = times[0] if times else ""
            sd = ""
        mean = statistics.mean(times) if times else ""
        cv = (sd / mean) if (sd != "" and mean) else ""
        drift = ""
        if len(series) >= 6:
            h = len(series) // 2
            m1, m2 = statistics.median(series[:h]), statistics.median(series[-h:])
            drift = (m2 / m1 - 1) if m1 > 0 else ""
        cores = [v for v in (fnum(r.get("avg_cores")) for r in ok) if v is not None]
        gutil = [v for v in (fnum(r.get("gpu_util_mean")) for r in ok) if v is not None]
        gmem = [v for v in (fnum(r.get("gpu_mem_peak_mb")) for r in ok) if v is not None]
        mism = sum(1 for r in rs if r.get("device_ok") == 0)
        flags = []
        if len(ok) < LOW_N:
            flags.append("low_n")
        if cv != "" and cv > HIGH_CV:
            flags.append("high_cv")
        if drift != "" and abs(drift) > DRIFT:
            flags.append("drift")
        if mism:
            flags.append("device_mismatch")
        out.append({
            "model_id": model_id, "config": config, "operation": op,
            "effective_logrows": rs[0]["effective_logrows"],
            "n_ok": len(ok), "n_failed": len(bad),
            "median_s": round(statistics.median(times), 4) if times else "",
            "mean_s": round(mean, 4) if mean != "" else "",
            "stdev_s": round(sd, 4) if sd != "" else "",
            "cv": round(cv, 4) if cv != "" else "",
            "min_s": times[0] if times else "", "max_s": times[-1] if times else "",
            "q1_s": round(q1, 4) if q1 != "" else "",
            "q3_s": round(q3, 4) if q3 != "" else "",
            "drift_pct": round(drift, 4) if drift != "" else "",
            "median_peak_ram_mb": round(statistics.median(rams), 1) if rams else "",
            "max_peak_ram_mb": max(rams) if rams else "",
            "median_avg_cores": round(statistics.median(cores), 2) if cores else "",
            "median_gpu_util_mean": round(statistics.median(gutil), 1) if gutil else "",
            "median_gpu_mem_peak_mb": round(statistics.median(gmem), 1) if gmem else "",
            "device_mismatch_n": mism,
            "first_failure_class": bad[0]["failure_class"] if bad else "",
            "reliability_flags": ";".join(flags),
        })
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(out)
    ui.line(ui.dim(f"  Summary CSV: {path}"))
    return out


# --------------------------------------------------------- controlli modelli

def sanity_check_models(prepared):
    """Errori/avvisi sui modelli prima di spendere ore di calcolo."""
    seen = {}
    for entry, *_ in prepared:
        key = str(entry["id"]).lower()
        if key in seen and seen[key] != entry["id"]:
            raise ValueError(
                f"ID del manifest che differiscono solo per maiuscole/minuscole: "
                f"{seen[key]!r} e {entry['id']!r}. Unificarli (i risultati verrebbero "
                f"duplicati o confusi).")
        seen[key] = entry["id"]
    for entry, model, _inp, info, _dig in prepared:
        arch = str(entry.get("architecture", "")).lower()
        if any(t in arch for t in ("cnn", "resnet", "conv", "mobilenet", "squeeze")) \
                and not any(o in info["ops"] for o in ("Conv", "ConvTranspose")):
            ui.warn(f"{entry['id']}: architecture '{entry.get('architecture')}' "
                  f"ma l'ONNX non contiene operatori Conv (ops: {sorted(info['ops'])}). "
                  f"File sbagliato?")
    by_shape = {}
    for entry, model, _inp, info, _dig in prepared:
        by_shape.setdefault((info["dense"], info["nodes"], info["op_counts"]), []).append(entry["id"])
    for ids in by_shape.values():
        if len(ids) > 1:
            ui.warn(f"Modelli con stessa struttura ONNX (parametri, nodi, "
                  f"operatori): {ids}. Hanno pesi diversi o sono lo stesso modello?")


# -------------------------------------------------------------------- main

def build_parser():
    parser = argparse.ArgumentParser(description="EZKL benchmark v4")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--only", help="Comma-separated model IDs")
    parser.add_argument("--runs", type=int, default=10,
                        help="Repetitions misurate di setup/prove/verify")
    parser.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True,
                        help="Ripetizione extra scartata (default: attiva)")
    parser.add_argument("--executable", default="ezkl")
    parser.add_argument("--config-index", type=int, action="append")
    parser.add_argument("--csv", default=str(RESULTS / "benchmark_results_v4.csv"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--prep-only", action="store_true")
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--skip-missing-input", action="store_true")
    parser.add_argument("--keep-artifacts", action="store_true")
    parser.add_argument("--timeout", type=float, default=None,
                        help="Timeout per operazione in secondi")
    parser.add_argument("--threads", type=int, default=None,
                        help="Imposta RAYON_NUM_THREADS")
    parser.add_argument("--pin-cpus", default=None,
                        help="Affinità CPU, es. '0-7' o '0,2,4,6' (ereditata da ezkl)")
    parser.add_argument("--tag", default="", help="Etichetta libera (es. 'cpu', 'icicle-cuda')")
    parser.add_argument("--expect-device", choices=["cpu", "gpu"], default=None,
                        help="Segnala/registra se i log dichiarano un device diverso")
    parser.add_argument("--order-seed", type=int, default=12345,
                        help="Seed dell'ordine casuale delle config tra i round")
    parser.add_argument("--no-randomize", action="store_true",
                        help="Config sempre nello stesso ordine in ogni round")
    parser.add_argument("--max-idle-cpu-pct", type=float, default=None,
                        help="Attende (max 5 min) che l'uso CPU di sistema scenda sotto questa soglia")
    parser.add_argument("--verbose", action="store_true", help="Mostra i comandi eseguiti")
    parser.add_argument("--no-color", action="store_true", help="Disattiva i colori")
    parser.add_argument("--logrows", type=int, default=17)
    parser.add_argument("--max-logrows", type=int, default=None)
    parser.add_argument("--calibration-target", default="resources",
                        choices=["resources", "resources/col-overflow", "accuracy"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calibrate", dest="calibrate", action="store_true")
    mode.add_argument("--no-calibrate", dest="calibrate", action="store_false")
    parser.set_defaults(calibrate=True)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.no_color:
        ui.color = False
    ui.verbose = args.verbose

    if args.runs < 1 or args.logrows < 1:
        parser.error("--runs and --logrows must be >= 1")
    if args.max_logrows is not None and args.max_logrows < args.logrows:
        parser.error("--max-logrows must be >= --logrows")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be >= 1")
    if args.config_index and any(i < 1 or i > len(CONFIGS) for i in args.config_index):
        parser.error(f"Valid config indices: 1-{len(CONFIGS)}")

    pinned = ""
    if args.pin_cpus:
        cpus = parse_cpu_list(args.pin_cpus)
        try:
            os.sched_setaffinity(0, cpus)       # ereditata dai processi figli
            pinned = args.pin_cpus
        except (AttributeError, OSError, ValueError) as exc:
            parser.error(f"--pin-cpus non applicabile: {exc}")

    manifest = Path(args.manifest).expanduser()
    if not manifest.is_absolute():
        manifest = ROOT / manifest
    entries = load_manifest(manifest)

    if args.only:
        selected = {x.strip() for x in args.only.split(",") if x.strip()}
        entries = [e for e in entries if e.get("id") in selected]
        found = {e.get("id") for e in entries}
        if selected - found:
            parser.error("Unknown model IDs: " + ", ".join(sorted(selected - found)))

    exe = shutil.which(args.executable)
    if not exe and not args.dry_run:
        parser.error(f"EZKL executable not found: {args.executable}")
    exe = exe or args.executable

    version = "not-run" if args.dry_run else ezkl_version(exe)
    binary_sha = sha256_file(Path(exe)) if (not args.dry_run and Path(exe).is_file()) else ""
    host = host_info(args.threads, pinned)

    env = os.environ.copy()
    if args.threads:
        env["RAYON_NUM_THREADS"] = str(args.threads)

    configs = CONFIGS
    if args.config_index:
        wanted = set(args.config_index)
        configs = [c for i, c in enumerate(CONFIGS, 1) if i in wanted]

    prep_ops = ["gen_settings"]
    if args.calibrate:
        prep_ops.append("calibrate_settings")
    prep_ops += ["compile_circuit", "gen_witness", "mock", "get_srs"]

    csv_path = Path(args.csv).expanduser()
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path
    if not args.dry_run:
        check_csv_schema(csv_path)      # fallire subito, non alla prima riga

    hash_to_ids = {}
    prepared = []
    skipped = []
    for entry in entries:
        if not entry.get("id"):
            skipped.append(("?", "manifest entry senza id"))
            continue
        try:
            model = resolve_model(entry)
            input_file = resolve_input(entry)
            if not model.is_file():
                skipped.append((entry["id"], f"modello mancante: {model}"))
                continue
            info = inspect_onnx(model)
            digest = sha256_file(model)
            hash_to_ids.setdefault(digest, []).append(entry["id"])
            prepared.append((entry, model, input_file, info, digest))
        except Exception as exc:  # noqa: BLE001
            skipped.append((entry.get("id"), f"ispezione ONNX fallita: {exc}"))

    gpu = GpuMonitor()
    group = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    ctx = {
        "args": args, "exe": exe, "env": env, "version": version,
        "binary_sha": binary_sha, "commit": git_commit(), "host": host,
        "group": group, "csv_path": csv_path, "rows": [], "seq": 0,
        "gpu": gpu, "device_warned": False, "sys_cpu_pct_pre": "", "rep": {},
    }
    rng = random.Random(args.order_seed)
    started = time.perf_counter()

    # ------------------------------------------------------------ intestazione
    ui.line(ui.bold("EZKL benchmark v4") + (ui.dim(" (dry run)") if args.dry_run else ""))
    ui.kv("EZKL", f"{version}" + (f" · sha256 {binary_sha[:12]}…" if binary_sha else "")
          + (f" · commit {ctx['commit'][:10]}" if ctx["commit"] else ""))
    ui.kv("Host", f"{host['cpu']} · {host['logical_cpus']} CPU · {fmt_ram(host['total_ram_mb'])} RAM · "
                  f"governor {host['cpu_governor'] or 'n/d'} · threads {host['rayon_threads']}"
                  + (f" · pin {pinned}" if pinned else ""))
    ui.kv("GPU", (f"{host['gpu_name']} · driver {host['gpu_driver']} · {host['gpu_mem_total_mb']} MB"
                  if host["gpu_name"] else "nessuna GPU rilevata")
          + f" · monitor pynvml: {'sì' if gpu.available else 'no'}")
    ui.kv("Plan", f"{len(prepared)} modello/i × {len(configs)} config · "
                  f"{args.runs} run misurati{' + 1 warm-up' if args.warmup else ''}")
    ui.kv("Prep", " → ".join(prep_ops))
    ui.kv("Misura", " → ".join(MEASURED_OPS)
          + f" · ordine config {'fisso' if args.no_randomize else f'casuale (seed {args.order_seed})'}"
          + f" · timeout {fmt_secs(args.timeout) if args.timeout else 'nessuno'}"
          + (f" · device atteso {args.expect_device.upper()}" if args.expect_device else ""))
    if not args.dry_run:
        ui.kv("Output", f"{csv_path}")
    ui.kv("Run group", group)

    for mid, why in skipped:
        ui.warn(f"{mid}: saltato, {why}")
    try:
        sanity_check_models(prepared)
    except ValueError as exc:
        ui.fail(str(exc))
        return 2
    if args.runs < LOW_N:
        ui.warn(f"--runs {args.runs} < {LOW_N}: mediane e CV poco affidabili.")
    cpus_n = host["logical_cpus"] or 1
    la = host["loadavg_1m_start"]
    if la != "" and la > 0.25 * cpus_n:
        ui.warn(f"load average {la} alto per {cpus_n} CPU all'avvio: misure rumorose. "
                "Controllare altri job sul nodo.")
    if host["cpu_governor"] and host["cpu_governor"] != "performance":
        ui.warn(f"CPU governor '{host['cpu_governor']}', non 'performance'.")
    if args.expect_device == "gpu" and not host["gpu_name"]:
        ui.warn("--expect-device gpu ma nvidia-smi non vede alcuna GPU.")

    prep_fail = []
    for entry, model, input_file, info, digest in prepared:
        dups = hash_to_ids[digest]
        model_meta = {
            "model_sha256": digest,
            "duplicate_model_ids": ",".join(dups) if len(dups) > 1 else "",
            "onnx_initializer_elements": info["dense"],
            "onnx_sparse_initializer_elements": info["sparse"],
            "onnx_nodes": info["nodes"], "onnx_op_counts": info["op_counts"],
            "input_elements": info["input_elements"],
        }
        ui.line()
        ui.line(f"{ui.cyan(ui.arrow)} {ui.bold(entry['id'])}  "
                + ui.dim(f"{info['dense']:,} parametri · {info['sparse']:,} sparsi · {info['nodes']} nodi"))
        if len(dups) > 1:
            ui.warn(f"stesso SHA-256 ONNX usato anche da: {dups}")

        if not input_file.is_file():
            msg = f"Input JSON mancante: {input_file}"
            if args.skip_missing_input:
                ui.skip(f"{entry['id']}: {msg}")
                continue
            ui.warn(f"{msg}; le fasi che lo richiedono falliranno.")

        # ---- fase PREP per tutte le config del modello
        states = []
        for cfg in configs:
            label = config_label(cfg)
            base = (RESULTS / "artifacts_v4" / slug(entry["id"]) / label / group)
            prep = make_paths(base / "prep", model, input_file, args.logrows,
                              mkdirs=not args.dry_run)
            ui.line(f"\n  {ui.dim('prep')}  {ui.bold(pretty_cfg(label))}")

            if args.dry_run:
                for op in prep_ops:
                    refresh_srs_path(prep, args.logrows)
                    ui.line(ui.dim("    $ " + " ".join(command_for(op, exe, prep, cfg, args))))
                if not args.prep_only:
                    rp = make_run_paths(prep, base / "run_001", copy_settings=False)
                    for op in MEASURED_OPS:
                        ui.line(ui.dim("    $ " + " ".join(command_for(op, exe, rp, cfg, args))))
                continue

            prep_ok = True
            for op in prep_ops:
                refresh_srs_path(prep, args.logrows)
                if not run_operation(op, ctx, entry, cfg, prep, 0, "prep", False, model_meta):
                    prep_ok = False
                    why = ctx["rows"][-1]["failure_class"] if ctx["rows"] else "prep"
                    prep_fail.append((entry["id"], label, f"prep/{op}: {why}"))
                    break
            if not prep_ok:
                ui.step("measured phase", None, ui.dim("saltata: prep fallito"), "skip")
                continue

            if not args.skip_accuracy:
                run_accuracy(ctx, entry, cfg, prep, model_meta)

            if not args.prep_only:
                states.append({"cfg": cfg, "label": label, "base": base, "prep": prep, "alive": True})

        if args.dry_run or args.prep_only or not states:
            continue

        # ---- fase MISURATA: round intercalati, ordine casuale delle config
        width = max(len(cfg_short(s["label"])) for s in states)
        ui.line(f"\n  {ui.dim('measure')}  {ui.bold(entry['id'])}  "
                + ui.dim(f"{len(states)} config · ordine {'fisso' if args.no_randomize else 'casuale per round'}"))
        start = 0 if args.warmup else 1
        t_model = time.perf_counter()
        for run_id in range(start, args.runs + 1):
            order = [s for s in states if s["alive"]]
            if not order:
                break
            if not args.no_randomize:
                rng.shuffle(order)
            warm = args.warmup and run_id == 0
            t_round = time.perf_counter()
            ui.line(f"\n  {ui.bold(f'round {run_id}/{args.runs}')}"
                    + (ui.dim("  warm-up (scartato)") if warm else ""))
            for s in order:
                cfg = s["cfg"]
                rp = make_run_paths(s["prep"], s["base"] / f"run_{run_id:03d}")
                refresh_srs_path(rp, args.logrows)
                ctx["sys_cpu_pct_pre"] = wait_idle(args.max_idle_cpu_pct)
                ctx["rep"] = {}
                rep_ok = True
                for op in MEASURED_OPS:
                    if not run_operation(op, ctx, entry, cfg, rp, run_id,
                                         "measured", warm, model_meta):
                        rep_ok = False
                        break
                print_rep(ctx, s["label"], run_id, warm, width + 2)
                if not args.keep_artifacts:
                    cleanup_run(rp)
                if not rep_ok and run_id == start:
                    s["alive"] = False
                    bad = next(((o, r) for o, r in ctx["rep"].items() if not r["success"]), ("?", {"failure": "?"}))
                    prep_fail.append((entry["id"], s["label"], f"misura/{bad[0]}: {bad[1]['failure']}"))
                    ui.warn(f"{cfg_short(s['label'])}: prima ripetizione fallita; "
                            "salto le successive per questa config.")
            done = run_id - start + 1
            total = args.runs - start + 1
            dt = time.perf_counter() - t_round
            avg = (time.perf_counter() - t_model) / done
            remaining = avg * (total - done)
            ui.line(ui.dim(f"  round {run_id} in {fmt_secs(dt)} · {done}/{total} · "
                           f"trascorso {fmt_secs(time.perf_counter() - t_model)}"
                           + (f" · ETA modello {fmt_secs(remaining)}" if remaining > 1 else "")))

    # ------------------------------------------------------------------ fine
    if args.dry_run:
        ui.line()
        ui.line(f"{len(prepared)} modello/i, {len(configs)} config: nessun comando eseguito.")
        return 0

    elapsed = time.perf_counter() - started
    summary_rows = write_summary(ctx["rows"], csv_path.with_name(csv_path.stem + "_summary.csv"))
    print_summary(summary_rows, prep_fail, elapsed)
    ok = sum(1 for r in ctx["rows"] if r["success"])
    ui.line()
    ui.line(f"  Operazioni: {ui.green(str(ok))} riuscite, "
            f"{ui.red(str(len(ctx['rows']) - ok)) if len(ctx['rows']) > ok else '0'} fallite · "
            f"CSV: {csv_path}")
    ui.line(ui.dim("  SIGKILL è classificato come possibile OOM, non come prova: "
                   "confermare con i log di OS/container/cgroup."))
    return 0 if ctx["rows"] else 2

if __name__ == "__main__":
    raise SystemExit(main())