import numpy as np
from PIL import Image

"""Local Reader fallback. One native API instance per pipeline. No shell or network."""
import ctypes as ct
import os
from concurrent.futures import ThreadPoolExecutor
from .config import CPUS, path


class Reader:
    def __init__(self):
        if os.name == "nt":
            base = path("tesseract")
            self.dll_path = os.add_dll_directory(str(base))
            lib = ct.CDLL(str(base / "libtesseract-5.dll"))
            tessdata = str(base / "tessdata").encode()
        else:
            from ctypes.util import find_library

            # Each orientation has its own handle. Limit libtesseract's nested
            # OpenMP teams independently from the Paddle and KIE subprocesses.
            limit = os.environ.get("OMP_THREAD_LIMIT")
            os.environ["OMP_THREAD_LIMIT"] = "1"
            try:
                lib = ct.CDLL(find_library("tesseract") or "libtesseract.so.5")
            finally:
                if limit is None:
                    os.environ.pop("OMP_THREAD_LIMIT", None)
                else:
                    os.environ["OMP_THREAD_LIMIT"] = limit
            tessdata = None  # Use the system language directory.
        self.dll = lib
        self.helpers = []
        ptr, s, i = ct.c_void_p, ct.c_char_p, ct.c_int
        for name, result, args in [
            ("Create", ptr, []),
            ("Init3", i, [s, s]),
            ("SetPageSegMode", None, [i]),
            ("SetImage", None, [s, i, i, i, i]),
            ("GetTsvText", ptr, [i]),
            ("Clear", None, []),
            ("Delete", None, []),
            ("ClearAdaptiveClassifier", None, []),
        ]:
            fn = getattr(lib, "TessBaseAPI" + name)
            fn.restype = result
            fn.argtypes = [] if name == "Create" else [ptr] + args
        lib.TessDeleteText.argtypes = [ptr]
        lib.TessDeleteText.restype = None
        self.api = lib.TessBaseAPICreate()
        if lib.TessBaseAPIInit3(self.api, tessdata, b"vie+eng"):
            raise RuntimeError("Không khởi tạo được Tesseract vie+eng")

    def orientation_scores(self, sample):
        from .preprocessing import quality

        # Never call the same Tesseract handle from two threads.
        count = min(CPUS, 4)
        while len(self.helpers) + 1 < count:
            self.helpers.append(Reader())
        handles = [self, *self.helpers]
        scores = [0.0] * 4

        def run(i):
            for n in range(i, 4, count):
                scores[n] = quality(handles[i].read(sample.rotate(-90 * n, expand=True)))

        with ThreadPoolExecutor(max_workers=count) as threads:
            list(threads.map(run, range(count)))
        return scores

    def close(self):
        for helper in self.helpers:
            helper.close()
        self.helpers.clear()
        if self.api:
            self.dll.TessBaseAPIDelete(self.api)
            self.api = None
            if os.name == "nt":
                self.dll_path.close()

    def read(self, image, mode=6):
        lib, api = self.dll, self.api
        lib.TessBaseAPIClearAdaptiveClassifier(api)
        lib.TessBaseAPISetPageSegMode(api, mode)
        data = image.convert("L").tobytes()
        lib.TessBaseAPISetImage(api, data, *image.size, 1, image.width)
        p = lib.TessBaseAPIGetTsvText(api, 0)
        if not p:
            raise RuntimeError("Tesseract TSV")
        try:
            rows = ct.string_at(p).decode("utf8").splitlines()
        finally:
            lib.TessDeleteText(p)
            lib.TessBaseAPIClear(api)
        words = []
        for line in rows:
            col = line.split("\t", 11)
            if len(col) != 12 or col[0] != "5" or not col[-1].strip():
                continue
            x, y, w, h = map(int, col[6:10])
            words.append(
                dict(
                    text=col[-1],
                    bbox=[x, y, x + w, y + h],
                    line=".".join(col[2:5]),
                    confidence=float(col[10]) / 100,
                )
            )
        return words


def paper_box(im):
    # Estimate paper from contiguous pale or bright pixels, independent of text roles.
    small = im.copy()
    small.thumbnail((600, 800))
    a = np.asarray(small, dtype="float32")
    gray = a.mean(2)
    mask = ((np.ptp(a, axis=2) < 32) & (gray > 90)) | (
        gray > max(155, np.percentile(gray, 88) - 22)
    )

    def span(values):
        cuts = np.flatnonzero(np.diff(np.r_[False, values, False]))
        return max(zip(cuts[::2], cuts[1::2]), key=lambda p: p[1] - p[0], default=(0, 0))

    x, r = span(mask.mean(0) > 0.48)
    if r - x < 0.45 * small.width:
        return None
    y, b = span(mask[:, x:r].mean(1) > 0.48)
    if b - y < 0.35 * small.height or (r - x) * (b - y) > 0.975 * gray.size:
        return None
    sx, sy = im.width / small.width, im.height / small.height
    return [round(x * sx), round(y * sy), round(r * sx), round(b * sy)]


def read_page(reader, im, debug):
    from PIL import ImageFilter
    from .preprocessing import quality
    import numpy as np

    raw = reader.read(im)
    debug["original_reader_words"] = raw
    box = paper_box(im)
    if not box:
        return raw
    debug["paper_candidate"] = box
    panel = im.crop(box).convert("L")
    local = panel.filter(ImageFilter.BoxBlur(max(9, min(panel.size) // 38)))
    enhanced = Image.fromarray(
        np.clip(218 + (np.asarray(panel, dtype="float32") - np.asarray(local)) * 3, 0, 255).astype(
            "uint8"
        )
    )
    refined = reader.read(enhanced)
    for w in refined:
        w["bbox"] = [v + box[i % 2] for i, v in enumerate(w["bbox"])]
    debug["refined_reader_words"] = refined

    def rank(words):
        return quality(words) / max(1, sum(len(w["text"]) for w in words)) ** 0.5

    if rank(refined) > rank(raw) and quality(refined) > 0.8 * quality(raw):
        debug["reader_selection"] = "local_contrast"
        return refined
    debug["reader_selection"] = "original"
    return raw
