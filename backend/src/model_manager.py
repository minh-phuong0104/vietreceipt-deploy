import atexit
import json
import subprocess
import sys
from threading import RLock
from .config import CFG, ROOT, path


class Worker:
    """JSON lines on local pipes. One long-lived process for Transformers 5 and Header VietOCR."""

    def __init__(self, device, executable=sys.executable, module="src.worker"):
        self.module = module
        self.proc = subprocess.Popen(
            [str(executable), "-u", "-X", "utf8", "-m", module, device],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf8",
            cwd=ROOT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def call(self, action, **fields):
        if self.proc.poll() is not None:
            raise RuntimeError(f"{self.module} đã dừng (mã {self.proc.returncode})")
        try:
            self.proc.stdin.write(json.dumps(dict(action=action, **fields), allow_nan=False) + "\n")
            self.proc.stdin.flush()
        except OSError as exc:
            raise RuntimeError(f"Không gửi được yêu cầu tới {self.module}") from exc
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"{self.module} kết thúc kết nối (mã {self.proc.poll()})")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["result"]

    def close(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(8)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
        self.proc.stdout.close()


def load_table(device):
    sys.path.insert(0, str(path("table")))
    from table_ocr.pipeline import Pipeline

    return Pipeline(device, CFG["threads"])


def load_footer():
    sys.path.insert(0, str(path("footer")))
    from bundles.footer_classifier.classifier_v2 import FooterClassifierV2

    return FooterClassifierV2()


class Manager:
    def __init__(self, device=None):
        self.device = device or CFG["device"]
        self.cache = {}
        self.accelerated = CFG.get("paddle_onednn", True)
        self.fallback_reason = None
        self.lock = RLock()
        atexit.register(self.close)

    def get(self, key):
        from .reader import Reader

        if key not in self.cache:
            factories = {
                "reader": Reader,
                "worker": lambda: Worker(self.device),
                "native_reader": lambda: Worker("cpu", path("reader_python"), "src.paddle_worker"),
                "native_footer": lambda: Worker(
                    "onednn" if self.accelerated else "plain",
                    path("footer_python"),
                    "src.paddle_worker",
                ),
                "table": lambda: load_table(self.device),
                "footer": load_footer,
            }
            self.cache[key] = factories[key]()
        return self.cache[key]

    def call(self, action, *, worker_key="worker", **fields):
        worker = self.get(worker_key)
        try:
            return worker.call(action, **fields)
        except (RuntimeError, ValueError) as exc:
            if worker_key != "native_footer" or not self.accelerated:
                raise
            self.accelerated = False
            self.fallback_reason = str(exc)
            self.cache.pop(worker_key, None)
            worker.close()
            return self.call(action, worker_key=worker_key, **fields)
        finally:
            if self.cache.get(worker_key) is worker and worker.proc.poll() is not None:
                self.cache.pop(worker_key, None)
                worker.close()

    def close(self):
        with self.lock:
            for obj in self.cache.values():
                if hasattr(obj, "close"):
                    obj.close()
            self.cache.clear()
