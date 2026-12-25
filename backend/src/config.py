import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf8"))


def path(key):
    target = ROOT / CFG[key]
    # Linux venv interpreters are symlinks. Resolving them drops pyvenv.cfg.
    return target.absolute() if key.endswith("_python") else target.resolve()


os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True",
    TOKENIZERS_PARALLELISM="false",
)


def available_cpus():
    """Respect Docker CPU quotas, CPU sets and explicit per-replica limits."""
    counts = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        counts.append(len(os.sched_getaffinity(0)))
    elif os.name == "nt":
        try:
            import psutil
            counts.append(len(psutil.Process().cpu_affinity()))
        except (ImportError, OSError, AttributeError):
            pass
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            counts.append(int(quota) // int(period))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    if os.getenv("VIETRECEIPT_CPUS"):
        counts.append(int(os.environ["VIETRECEIPT_CPUS"]))
    return max(1, min(counts))


CPUS = available_cpus()
CFG["threads"] = min(CFG["threads"], CPUS)
CFG["paddle_threads"] = min(CFG.get("paddle_threads", 8), CPUS)
if os.name != "nt":
    for key in ("reader_python", "footer_python"):
        CFG[key] = CFG[key].replace("Scripts/python.exe", "bin/python")
os.environ.setdefault("OMP_NUM_THREADS", str(min(2, CPUS)))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(min(2, CPUS)))
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", str(min(4, CPUS)))
