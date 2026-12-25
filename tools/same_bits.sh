#!/bin/sh
# Builds the engine for five kinds of processors and runs the same model on each. All lines have to start the same.
# It needs clang, an ARM compiler with qemu-aarch64, and Emscripten with node.
set -e
model=${1:-models/small.rve}
out=build/same_bits
mkdir -p $out
sources="tools/fingerprint.cpp src/detect.cpp src/engine.cpp src/onnx.cpp src/quantize.cpp"
flags="-std=c++20 -O3 -ffp-contract=off -Wno-psabi"

clang++ $flags -march=native $sources -o $out/native -pthread 2>/dev/null
clang++ $flags -march=haswell $sources -o $out/avx2 -pthread
clang++ $flags -march=x86-64 $sources -o $out/plain -pthread
aarch64-linux-gnu-g++ $flags -march=armv8.2-a+dotprod -static $sources -o $out/arm -pthread
sh tools/build_web.sh $out

$out/native $model
$out/avx2 $model
$out/plain $model
qemu-aarch64 -cpu max $out/arm $model
node tools/fingerprint.mjs $out/engine.wasm $model
