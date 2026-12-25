/* The engine for other languages: Python uses it as a shared library, and the browser as WebAssembly. */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rve_engine rve_engine;

/* Each function that can fail gives a null pointer or -1, and rve_error() says why. */
const char* rve_error(void);
const char* rve_processor(void);

/* Rounds an ONNX network with `count` example images of floats. The result belongs to the caller: see rve_free(). */
uint8_t* rve_quantize(const uint8_t* onnx, size_t onnx_size, const float* images, int count, size_t* size);
void rve_free(void* memory);

/* `height` and `width` choose the size of the input and have to be multiples of 32. Zeros keep the size of the model. */
rve_engine* rve_open(const uint8_t* model, size_t size, int height, int width, int threads, int share, int portable);
void rve_close(rve_engine* engine);
void rve_input_size(const rve_engine* engine, int* height, int* width, int* channels);

int rve_run(rve_engine* engine, const uint8_t* image);

int rve_output_count(const rve_engine* engine);
const float* rve_output(const rve_engine* engine, int index, int* height, int* width, int* channels);
size_t rve_memory(const rve_engine* engine, int shared);
/* Writes four numbers for each block of memory: offset, size, first step, last step. Gives how many blocks there are. */
int rve_memory_plan(const rve_engine* engine, double* blocks, int room);

/* For engines that do not share memory: how strongly each pixel reacts after a step. `activity` may be null to only get the
   size. */
int rve_step_count(const rve_engine* engine);
int rve_activity(const rve_engine* engine, int step, float* activity, int* height, int* width);

/* Places a photo of red, green, blue and unused bytes on the input, and gives the scale. */
float rve_place_photo(const rve_engine* engine, const uint8_t* photo, int width, int height, uint8_t* image);
/* Writes up to `room` boxes of 6 numbers: left, top, right, bottom, score, kind. Gives how many there are. */
int rve_find_boxes(const rve_engine* engine, float scale, float least_score, float most_overlap, float* boxes, int room);

#ifdef __cplusplus
}
#endif
