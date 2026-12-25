"""What the studies share: photos, networks, and the reading of boxes from ONNX Runtime."""

import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

ROOT = Path(__file__).parent.parent
DATA = Path("/data/coco") if Path("/data/coco").exists() else Path.home() / "data" / "coco"
NETWORKS = {"small": "yolox_nano", "large": "yolox_tiny"}
SIDE = 416  # pixels, the size that both networks were trained for
CELLS = (8, 16, 32)  # pixels of the input for one cell of each grid


def photos(folder):
    return sorted((DATA / folder).glob("*.jpg"))


def read(path):
    return cv2.imread(str(path))[:, :, ::-1].copy()


def size_for(photo, side):
    """The smallest input that fits a photo whose longer side becomes `side` pixels."""
    height, width = photo.shape[:2]
    scale = side / max(height, width)
    return tuple(int(np.ceil(int(edge * scale) / 32)) * 32 for edge in (height, width))


def open_onnx(path, threads):
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def run_onnx(session, image):
    return session.run(None, {"images": image.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]


def boxes_from_onnx(answers, shape, scale, least_score, most_overlap):
    """The same reading as src/detect.cpp, for the single table that the ONNX file gives."""
    height, width = shape[:2]
    corners, cells = [], []
    for cell in CELLS:
        y, x = np.mgrid[: height // cell, : width // cell]
        corners.append(np.stack([x.ravel(), y.ravel()], 1))
        cells.append(np.full((x.size, 1), cell))
    corners, cells = np.concatenate(corners), np.concatenate(cells)
    middle = (answers[:, :2] + corners) * cells / scale
    half = np.exp(answers[:, 2:4]) * cells / scale / 2
    scores = answers[:, 4:5] * answers[:, 5:]
    place, kind = np.nonzero(scores >= least_score)
    table = np.column_stack(
        [middle[place] - half[place], middle[place] + half[place], scores[place, kind], kind]
    )
    table = table[np.argsort(-table[:, 4], kind="stable")]
    # Boxes of different kinds never compete, so each kind is moved to a place of its own.
    moved = table[:, :4] + table[:, 5:] * 1e5
    area = np.prod(moved[:, 2:] - moved[:, :2], 1)
    left, kept = np.arange(len(table)), []
    while len(left):
        best, left = left[0], left[1:]
        kept.append(best)
        inside = np.minimum(moved[best, 2:], moved[left, 2:]) - np.maximum(
            moved[best, :2], moved[left, :2]
        )
        shared = np.prod(np.clip(inside, 0, None), 1)
        left = left[shared / (area[best] + area[left] - shared) <= most_overlap]
    return table[kept]


def save(name, result):
    path = ROOT / "results" / f"{name}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    print("wrote", path)
