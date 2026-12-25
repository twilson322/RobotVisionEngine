"""Finds the objects in a photo: python3 -m tools.detect photo.jpg [small or large]. Writes
found.jpg."""

import sys
from pathlib import Path

import cv2

import rve

NAMES = (Path(__file__).parent / "kinds.txt").read_text().split("\n")


def main(photo_name, network="large"):
    photo = cv2.imread(photo_name)
    if photo is None:
        sys.exit(f"{photo_name} is not a photo")
    engine = rve.Engine(Path(f"models/{network}.rve").read_bytes(), threads=2)
    image, scale = engine.place(photo[:, :, ::-1])
    engine.run(image)
    for *corners, score, kind in engine.boxes(scale):
        left, top, right, bottom = (int(edge) for edge in corners)
        print(f"{NAMES[int(kind)]:15} {score:.0%}  from ({left}, {top}) to ({right}, {bottom})")
        cv2.rectangle(photo, (left, top), (right, bottom), (30, 80, 240), 2)
        cv2.putText(photo, NAMES[int(kind)], (left + 4, top + 18), 0, 0.6, (30, 80, 240), 2)
    cv2.imwrite("found.jpg", photo)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*sys.argv[1:])
