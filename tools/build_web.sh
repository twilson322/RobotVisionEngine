#!/bin/sh
# Builds the engine for the browser. usage: tools/build_web.sh <folder>. It needs Emscripten.
set -e
exports=_malloc,_free,_rve_open,_rve_close,_rve_run,_rve_output,_rve_input_size,_rve_place_photo,_rve_find_boxes,_rve_memory,_rve_error,_rve_step_count,_rve_activity
em++ -std=c++20 -O3 -ffp-contract=off -msimd128 --no-entry -sSTANDALONE_WASM -sALLOW_MEMORY_GROWTH=1 \
    -sEXPORTED_FUNCTIONS=$exports src/api.cpp src/detect.cpp src/engine.cpp src/onnx.cpp src/quantize.cpp \
    -o "$1/engine.wasm"
