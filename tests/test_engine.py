import numpy as np
import onnxruntime
import pytest

import rve

from .networks import RandomNetwork, smooth_images

SIDE = 64


def make(seed, steps=14):
    network = RandomNetwork(seed, SIDE).build(steps)
    images = smooth_images(np.random.default_rng(seed), 6, SIDE)
    return network, images, rve.quantize(network, images)


def same(ones, others):
    return all(np.array_equal(a, b) for a, b in zip(ones, others, strict=True))


@pytest.mark.parametrize("seed", range(120))
def test_random_networks(seed):
    network, images, model = make(seed)
    session = onnxruntime.InferenceSession(network, providers=["CPUExecutionProvider"])
    wanted = session.run(None, {"images": images[:1].transpose(0, 3, 1, 2).astype(np.float32)})[0]
    answer = rve.Engine(model).run(images[0])
    miss = np.abs(answer[0].transpose(2, 0, 1) - wanted[0]).mean()
    assert miss < 0.15 * max(wanted.std(), 0.1)

    assert same(answer, rve.Engine(model, portable=True).run(images[0]))
    assert same(answer, rve.Engine(model, threads=2).run(images[0]))
    assert same(answer, rve.Engine(model, share=False).run(images[0]))


@pytest.mark.parametrize("seed", range(10))
def test_several_outputs(seed):
    network = RandomNetwork(seed, SIDE).build(14, outputs=3)
    images = smooth_images(np.random.default_rng(seed), 6, SIDE)
    session = onnxruntime.InferenceSession(network, providers=["CPUExecutionProvider"])
    wanted = session.run(None, {"images": images[:1].transpose(0, 3, 1, 2).astype(np.float32)})
    answers = rve.Engine(rve.quantize(network, images)).run(images[0])
    for answer, right in zip(answers, wanted, strict=True):
        assert np.abs(answer.transpose(2, 0, 1) - right[0]).mean() < 0.15 * max(right.std(), 0.1)


def test_outputs_inside_the_network_are_refused():
    images = smooth_images(np.random.default_rng(0), 1, SIDE)
    with pytest.raises(RuntimeError, match="another step reads the output"):
        rve.quantize(RandomNetwork(0, SIDE).build(5, inside=True), images)


def test_sharing_saves_memory():
    engine = rve.Engine(make(3)[2])
    assert engine.memory() < 0.7 * engine.memory(shared=False)


@pytest.mark.parametrize("seed", range(10))
def test_blocks_never_overlap(seed):
    plan = rve.Engine(make(seed)[2]).memory_plan()
    for k, (offset, size, first, last) in enumerate(plan):
        others = plan[k + 1 :]
        same_time = (others[:, 2] <= last) & (first <= others[:, 3])
        same_place = (others[:, 0] < offset + size) & (offset < others[:, 0] + others[:, 1])
        assert not (same_time & same_place).any()


def test_activity_needs_unshared_memory():
    _, images, model = make(4)
    engine = rve.Engine(model, share=False)
    engine.run(images[0])
    assert engine.activity(0).shape == (SIDE // 2, SIDE // 2) and engine.activity(0).max() > 0
    with pytest.raises(RuntimeError):
        rve.Engine(model).activity(0)


def test_other_input_sizes():
    _, _, model = make(1)
    image = smooth_images(np.random.default_rng(0), 1, 128)[0]
    wide = rve.Engine(model, (64, 128)).run(image[:64])
    assert wide[0].shape[1] == 2 * wide[0].shape[0]
    with pytest.raises(RuntimeError, match="multiple of 32"):
        rve.Engine(model, (64, 100))


def test_wrong_image_is_refused():
    with pytest.raises(ValueError):
        rve.Engine(make(0)[2]).run(np.zeros((8, 8, 3), np.uint8))


def test_damaged_files_are_refused_or_run():
    """A changed byte may give another answer, but never a crash."""
    _, images, model = make(2)
    dice = np.random.default_rng(0)
    refused = 0
    for _ in range(300):
        damaged = bytearray(model)
        damaged[dice.integers(0, 4000)] = dice.integers(0, 256)
        try:
            engine = rve.Engine(bytes(damaged))
            if engine.shape == images[0].shape:
                engine.run(images[0])
        except RuntimeError:
            refused += 1
    assert refused > 50
    for length in range(0, len(model), 997):
        with pytest.raises(RuntimeError):
            rve.Engine(model[:length])
