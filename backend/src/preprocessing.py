import numpy as np
from PIL import Image, ImageOps
from .config import CFG


def corners(b):
    x, y, r, s = b
    return [[x, y], [r, y], [r, s], [x, s]]


def project(poly, matrix):
    a = np.array(poly, dtype=float)
    return (a @ matrix[:2, :2].T + matrix[:2, 2]).tolist()


def exif_matrix(k, w, h):
    return np.array(
        [
            (1, 0, 0, 0, 1, 0),
            (-1, 0, w, 0, 1, 0),
            (-1, 0, w, 0, -1, h),
            (1, 0, 0, 0, -1, h),
            (0, 1, 0, 1, 0, 0),
            (0, -1, h, 1, 0, 0),
            (0, -1, h, -1, 0, w),
            (0, 1, 0, -1, 0, w),
        ][k - 1 if k in range(1, 9) else 0]
        + (0, 0, 1),
        float,
    ).reshape(3, 3)


def correct_skew(im):
    import cv2

    # Estimate from many short aligned strokes. Do not resample uncertain pages.
    a = np.array(im.convert("L"))
    scale = min(1, 1800 / max(im.size))
    if scale < 1:
        a = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    edge = cv2.Canny(a, 70, 170)
    segments = cv2.HoughLinesP(
        edge, 1, np.pi / 720, 40, minLineLength=max(40, a.shape[1] // 14), maxLineGap=12
    )
    if segments is None:
        return 0.0
    v = segments[:, 0, 2:] - segments[:, 0, :2]
    angles = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    near = angles[np.abs(angles) < 13]
    if len(near) < 7:
        return 0.0
    deg = float(np.median(near))
    return deg if abs(deg) > 1.25 and np.median(np.abs(near - deg)) < 1.4 else 0.0


def quality(words):
    return sum(
        min(12, len(w["text"])) * w["confidence"] ** 2
        for w in words
        if w["confidence"] > 0.25 and any(c.isalnum() for c in w["text"])
    )


def prepare(original, reader):
    k = original.getexif().get(274, 1)
    m = exif_matrix(k, *original.size)
    im = ImageOps.exif_transpose(original).convert("RGB")
    im.info.clear()
    turns = 0
    scores = []
    if reader:
        sample = im.copy()
        sample.thumbnail((1350, 1350))
        scores = reader.orientation_scores(sample)
        if max(scores) > max(4, 1.1 * scores[0]):
            turns = int(np.argmax(scores))
    if turns:
        m = exif_matrix([1, 6, 3, 8][turns], *im.size) @ m
        im = im.rotate(-90 * turns, expand=True)
    deg = correct_skew(im) if CFG["deskew"] else 0.0
    if deg:
        import cv2

        w, h = im.size
        t = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1), [0, 0, 1]])
        pts = np.array(project(corners([0, 0, w, h]), t))
        t[:2, 2] -= pts.min(axis=0)
        dims = tuple(np.ceil(np.ptp(pts, axis=0)).astype(int))
        im = Image.fromarray(
            cv2.warpAffine(
                np.array(im), t[:2], dims, flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255)
            )
        )
        m = t @ m
    return im, dict(
        exif=k,
        clockwise=90 * turns,
        ocr_orientation_scores=scores,
        deskew_ccw=deg,
        raw_size=original.size,
        size=im.size,
        raw_to_page=m.tolist(),
        page_to_raw=np.linalg.inv(m).tolist(),
    )
