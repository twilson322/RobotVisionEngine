"""Random networks from the steps that the engine knows."""

import numpy as np
from onnx import TensorProto, helper, numpy_helper


class RandomNetwork:
    def __init__(self, seed, side=64):
        self.dice = np.random.default_rng(seed)
        self.nodes, self.constants = [], []
        self.tensors = {"images": (side, 3)}  # name: size and channels
        self.side = side

    def constant(self, values):
        name = f"c{len(self.constants)}"
        self.constants.append(numpy_helper.from_array(np.asarray(values), name))
        return name

    def add(self, kind, inputs, size, channels, **settings):
        name = f"t{len(self.nodes)}"
        self.nodes.append(helper.make_node(kind, inputs, [name], **settings))
        self.tensors[name] = (size, channels)
        return name

    def pick(self, fits=lambda size, channels: True):
        names = [n for n, shape in self.tensors.items() if n != "images" and fits(*shape)]
        return self.dice.choice(names) if names else None

    def convolve(self, source, channels, kernel, stride=1, depthwise=False, curve="silu"):
        size, inputs = self.tensors[source]
        shape = (channels, 1 if depthwise else inputs, kernel, kernel)
        spread = 1.5 / np.sqrt(np.prod(shape[1:])) * (1 / 128 if source == "images" else 1)
        weights = self.dice.normal(0, spread, shape).astype(np.float32)
        bias = self.dice.normal(0, 0.3, channels).astype(np.float32)
        out = self.add(
            "Conv",
            [source, self.constant(weights), self.constant(bias)],
            (size + 2 * (kernel // 2) - kernel) // stride + 1,
            channels,
            kernel_shape=[kernel] * 2,
            strides=[stride] * 2,
            pads=[kernel // 2] * 4,
            group=inputs if depthwise else 1,
        )
        if curve == "silu":
            shape = self.tensors.pop(out)
            bent = self.add("Sigmoid", [out], *shape)
            del self.tensors[bent]
            out = self.add("Mul", [out, bent], *shape)
        return out

    def grow(self):
        kind = self.dice.choice(["mix", "filter", "add", "join", "pool", "enlarge"])
        source = self.pick()
        size, channels = self.tensors[source]
        if kind == "mix":
            stride = 2 if size >= 16 and self.dice.random() < 0.3 else 1
            kernel, outputs = self.dice.choice([1, 3, 5]), int(self.dice.integers(1, 70))
            self.convolve(source, outputs, int(kernel), stride)
        elif kind == "filter":
            self.convolve(source, channels, int(self.dice.choice([3, 5])), depthwise=True)
        elif kind == "pool":
            kernel = int(self.dice.choice([3, 5, 9]))
            window = dict(kernel_shape=[kernel] * 2, strides=[1, 1], pads=[kernel // 2] * 4)
            self.add("MaxPool", [source], size, channels, **window)
        elif kind == "enlarge" and size <= 32:
            factors = self.constant(np.array([1, 1, 2, 2], np.float32))
            style = dict(mode="nearest", nearest_mode="floor")
            style["coordinate_transformation_mode"] = "asymmetric"
            self.add("Resize", [source, "", factors], size * 2, channels, **style)
        elif kind == "add":
            other = self.pick(lambda s, c: (s, c) == (size, channels))
            self.add("Add", [source, other], size, channels)
        elif kind == "join":
            others = [self.pick(lambda s, _: s == size) for _ in range(self.dice.integers(1, 4))]
            total = channels + sum(self.tensors[other][1] for other in others)
            if total <= 200:
                self.add("Concat", [source, *others], size, total, axis=1)

    def build(self, steps, outputs=1, inside=False):
        """With `inside`, a tensor that the last step reads is an output too."""
        self.convolve("images", 16, 3, 2)
        for _ in range(steps):
            self.grow()
        sources = [self.pick() for _ in range(outputs)]
        lasts = [self.convolve(source, 7, 1, curve=None) for source in sources]

        def described(name):
            size, channels = self.tensors[name]
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, (1, channels, size, size))

        ends = [described(name) for name in lasts + sources[:inside]]
        graph = helper.make_graph(self.nodes, "random", [described("images")], ends, self.constants)
        opset = helper.make_opsetid("", 13)
        return helper.make_model(graph, opset_imports=[opset], ir_version=9).SerializeToString()


def smooth_images(dice, count, side):
    """Blurry random pictures, because networks never see pure noise."""
    coarse = dice.uniform(0, 255, (count, 8, 8, 3))
    return np.repeat(np.repeat(coarse, side // 8, 1), side // 8, 2).astype(np.uint8)
