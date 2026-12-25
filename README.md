# Robot Vision Engine

A neural network engine written from scratch in C++20. It reads an ONNX detector, rounds it to 8 bits, plans its memory and runs it on x86, ARM and in the browser, with the same bits everywhere. There are no dependencies apart from the standard library.

```python
import rve

model = rve.quantize(open("models/yolox_nano.onnx", "rb").read(), example_images)
engine = rve.Engine(model, threads=2)
image, scale = engine.place(photo)
engine.run(image)
print(engine.boxes(scale))  # left, top, right, bottom, score, kind
```

Project page, where it runs in your browser: https://whoistristanwilson.com/robot-vision-engine/

## Results

COCO val2017, all 5,000 photos, input 416 x 416. Times are medians on two cores of an Intel Xeon with AVX-512.

- YOLOX-Tiny: AP 32.7 with 8 bits, 33.0 in full precision. 2.1 times faster than ONNX Runtime on one core.
- YOLOX-Nano: AP 25.3 with 8 bits, 26.0 in full precision. ONNX Runtime's static quantization with its default calibration gets 6.7.
- With 8 bits, ONNX Runtime is as fast as my engine for the small network and takes 1.4 times as long for the large one.
- YOLOX-Nano needs 1.2 MB of working memory instead of 10.3 MB.

## How It Works

1. **Reader** (`src/onnx.cpp`): a small protocol buffer parser. It joins convolutions with their activation functions, and recognizes the focus layer.
2. **Quantizer** (`src/quantize.cpp`): scales and zero points for every channel of every tensor. The scale of an input channel is folded into the weights, so the inner loops do not change.
3. **Planner** (`src/engine.cpp`): concatenations write their parts in place, and tensors with separate lifetimes share memory (greedy by size, first fit).
4. **Kernels** (`src/kernels.h`): the loops are written once. AVX-512 VNNI, AVX2, NEON with dot products, WebAssembly SIMD and plain C++ each describe their vectors in about 30 lines.
5. **Same bits**: SiLU uses its own exponential, made of sums, products and one division. The build forbids fused multiply-add.

## Limits

- It knows the layers of YOLOX-like detectors: convolutions (full and depthwise), SiLU, sigmoid, additions, concatenations, max pooling, nearest upsampling and focus.
- CPU only.
- The ARM build was checked for its answers in an emulator. Its speed was not measured on a chip.
- The comparison uses ONNX Runtime's default 8-bit calibration. Other settings may do better.

## Running It

```
pip install -r requirements.txt
cmake -B build && cmake --build build
python3 -m pytest tests
python3 -m tools.detect photo.jpg
```

The studies need COCO val2017, 64 photos of train2017 as examples in `~/data/coco`, and the original networks from the YOLOX releases in `models/`.

```
python3 -m study.prepare
python3 -m study.accuracy
python3 -m study.speed
sh tools/same_bits.sh models/small.rve
```

## Networks

`models/*.rve` are 8-bit versions of [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) Nano and Tiny by Megvii, shared under the Apache License 2.0.
