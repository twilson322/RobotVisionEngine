"""Milliseconds for one photo. Nothing else should run on the computer at the same time."""

import time

import numpy as np

import rve

from .common import NETWORKS, ROOT, open_onnx, photos, read, run_onnx, save, size_for

ROUNDS = 80
SIDES = (224, 320, 416, 512, 640)


def typical_time(work, *arguments):
    for _ in range(10):
        work(*arguments)
    times = []
    for _ in range(ROUNDS):
        begin = time.perf_counter()
        work(*arguments)
        times.append(time.perf_counter() - begin)
    return 1000 * float(np.median(times))


def main():
    photo = read(photos("val2017")[7])
    result = {"processor": rve.PROCESSOR, "networks": {}}
    for name, file in NETWORKS.items():
        model = (ROOT / "models" / f"{name}.rve").read_bytes()
        original = ROOT / "models" / f"{file}.onnx"
        square = rve.Engine(model)
        image, _ = square.place(photo)
        row = {
            "megabytes": {"model": len(model) / 1e6, "original": original.stat().st_size / 1e6},
            "working memory": {
                "shared": square.memory() / 1e6,
                "not shared": square.memory(shared=False) / 1e6,
            },
            "fitted": {},
        }
        for cores in (1, 2):
            engine = rve.Engine(model, threads=cores)
            plain = open_onnx(original, cores)
            eight_bit = open_onnx(ROOT / "models" / f"{name}_int8.onnx", cores)
            row[f"{cores} cores"] = {
                "engine": typical_time(engine.run, image),
                "ONNX Runtime": typical_time(run_onnx, plain, image),
                "ONNX Runtime 8-bit": typical_time(run_onnx, eight_bit, image),
            }
        for side in SIDES:
            engine = rve.Engine(model, size_for(photo, side), threads=2)
            fitted, _ = engine.place(photo)
            row["fitted"][side] = typical_time(engine.run, fitted)
        result["networks"][name] = row
        print(name, row)
    save("speed", result)


if __name__ == "__main__":
    main()
