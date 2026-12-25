"""Makes the 8-bit models: ours, and one of ONNX Runtime for comparison. Both see the same example
photos."""

import numpy as np
import onnx
from onnx import version_converter
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

import rve

from .common import NETWORKS, ROOT, SIDE, photos, read

EXAMPLES = 64
GRAY = 114


def example_images():
    import cv2

    images = np.full((EXAMPLES, SIDE, SIDE, 3), GRAY, np.float32)
    for image, path in zip(images, photos("examples")[:EXAMPLES], strict=True):
        photo = read(path)[:, :, ::-1]
        scale = SIDE / max(photo.shape)
        small = cv2.resize(photo, None, fx=scale, fy=scale)
        image[: small.shape[0], : small.shape[1]] = small[:SIDE, :SIDE]
    return images


class Examples(CalibrationDataReader):
    def __init__(self, images):
        self._images = iter(images)

    def get_next(self):
        image = next(self._images, None)
        return None if image is None else {"images": image.transpose(2, 0, 1)[None]}


def last_nodes(path):
    """The nodes that only arrange the answers. Boxes and scores would have to share a scale in
    them."""
    graph = onnx.load(path).graph
    first = next(k for k, node in enumerate(graph.node) if node.op_type == "Reshape")
    readers = {name for node in graph.node[first:] for name in node.input}
    last = [node for k, node in enumerate(graph.node) if k >= first or set(node.output) & readers]
    makers = {name for node in last for name in node.input}
    last += [n for n in graph.node if n.op_type == "Sigmoid" and set(n.output) & makers]
    return sorted({node.name for node in last})


def main():
    images = example_images()
    for name, file in NETWORKS.items():
        original = ROOT / "models" / f"{file}.onnx"
        (ROOT / "models" / f"{name}.rve").write_bytes(rve.quantize(original.read_bytes(), images))
        prepared = ROOT / "models" / f"{name}_prepared.onnx"
        # Older files can not store one scale per channel.
        onnx.save(version_converter.convert_version(onnx.load(original), 13), prepared)
        quant_pre_process(str(prepared), str(prepared))
        quantize_static(
            str(prepared),
            str(ROOT / "models" / f"{name}_int8.onnx"),
            Examples(images),
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            nodes_to_exclude=last_nodes(prepared),
        )
        prepared.unlink()


if __name__ == "__main__":
    main()
