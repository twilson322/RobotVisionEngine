"""Average precision on the 5,000 validation photos of COCO."""

import contextlib
import io
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import rve

from .common import (
    DATA,
    NETWORKS,
    ROOT,
    SIDE,
    boxes_from_onnx,
    open_onnx,
    photos,
    read,
    run_onnx,
    save,
    size_for,
)

LEAST_SCORE, MOST_OVERLAP = 0.001, 0.65  # what the authors of YOLOX used
SIDES = (224, 320, 416, 512, 640)


def with_onnx(path):
    session = open_onnx(path, 1)
    placer = rve.Engine((ROOT / "models" / "small.rve").read_bytes())

    def find(photo):
        image, scale = placer.place(photo)
        return boxes_from_onnx(
            run_onnx(session, image), image.shape, scale, LEAST_SCORE, MOST_OVERLAP
        )

    return find


def with_engine(name, side, fitted):
    model = (ROOT / "models" / f"{name}.rve").read_bytes()
    engines = {}

    def find(photo):
        size = size_for(photo, side) if fitted else (side, side)
        if size not in engines:
            engines[size] = rve.Engine(model, size)
        engine = engines[size]
        image, scale = engine.place(photo)
        engine.run(image)
        return engine.boxes(scale, LEAST_SCORE, MOST_OVERLAP)

    return find


def cases():
    for name, file in NETWORKS.items():
        yield f"{name}, original", with_onnx, (ROOT / "models" / f"{file}.onnx",)
        yield f"{name}, ONNX Runtime 8-bit", with_onnx, (ROOT / "models" / f"{name}_int8.onnx",)
        yield f"{name}, engine", with_engine, (name, SIDE, False)
        for side in SIDES:
            yield f"{name}, engine fitted {side}", with_engine, (name, side, True)


MOST_BOXES = 300  # for each photo, best first


def find_all(job):
    maker, arguments, paths, kinds = job
    find = maker(*arguments)
    found = []
    for path in paths:
        boxes = find(read(path))
        for left, top, right, bottom, score, kind in boxes[:MOST_BOXES]:
            found.append(
                [int(path.stem), left, top, right - left, bottom - top, score, kinds[int(kind)]]
            )
    return np.array(found)


def precision(truth, found):
    with contextlib.redirect_stdout(io.StringIO()):
        judge = COCOeval(truth, truth.loadRes(found), "bbox")
        judge.evaluate()
        judge.accumulate()
        judge.summarize()
    return {"precision": float(judge.stats[0]), "precision at half overlap": float(judge.stats[1])}


def main():
    truth = COCO(str(DATA / "instances_val2017.json"))
    paths, kinds = photos("val2017"), sorted(truth.getCatIds())
    saved = ROOT / "results" / "accuracy.json"
    results = json.loads(saved.read_text())["cases"] if saved.exists() else {}
    for label, maker, arguments in cases():
        if label in results:
            continue
        with ProcessPoolExecutor(2) as pool:
            halves = [(maker, arguments, paths[k::2], kinds) for k in range(2)]
            found = np.concatenate(list(pool.map(find_all, halves)))
        results[label] = precision(truth, found)
        print(label, results[label], flush=True)
        save("accuracy", {"photos": len(paths), "cases": results})


if __name__ == "__main__":
    main()
