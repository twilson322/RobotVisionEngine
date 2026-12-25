#include "api.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>

#include "detect.h"

struct rve_engine {
    rve::Engine engine;
};

namespace {

thread_local std::string last_error;

template <class Work, class Answer>
Answer guarded(Answer if_it_fails, Work work) {
    try {
        return work();
    } catch (const std::exception& error) {
        last_error = error.what();
        return if_it_fails;
    }
}

std::size_t input_bytes(const rve_engine* engine) {
    const rve::Shape& shape = engine->engine.input_shape();
    return std::size_t(shape.height) * shape.width * shape.channels;
}

void write_shape(const rve::Shape& shape, int* height, int* width, int* channels) {
    *height = shape.height;
    *width = shape.width;
    *channels = shape.channels;
}

}  // namespace

extern "C" {

const char* rve_error(void) { return last_error.c_str(); }
const char* rve_processor(void) { return rve::Engine::processor(); }

uint8_t* rve_quantize(const uint8_t* onnx, size_t onnx_size, const float* images, int count, size_t* size) {
    return guarded<>(static_cast<uint8_t*>(nullptr), [&] {
        rve::Graph graph = rve::read_onnx({onnx, onnx_size});
        const rve::Shape shape = graph.tensors[graph.input].shape;
        const std::size_t one = std::size_t(shape.height) * shape.width * shape.channels;
        const auto example = [&](int k) { return std::span<const float>(images + k * one, one); };
        const auto file = rve::save(rve::quantize(std::move(graph), example, count));
        auto* copy = static_cast<uint8_t*>(std::malloc(file.size()));
        std::memcpy(copy, file.data(), *size = file.size());
        return copy;
    });
}

void rve_free(void* memory) { std::free(memory); }

rve_engine* rve_open(const uint8_t* model, size_t size, int height, int width, int threads, int share, int portable) {
    return guarded<>(static_cast<rve_engine*>(nullptr), [&] {
        rve::Program program = rve::load({model, size});
        if (height > 0 && width > 0) rve::resize(program.graph, height, width);
        return new rve_engine{rve::Engine(program, {std::max(threads, 1), share != 0, portable != 0})};
    });
}

void rve_close(rve_engine* engine) { delete engine; }

void rve_input_size(const rve_engine* engine, int* height, int* width, int* channels) {
    write_shape(engine->engine.input_shape(), height, width, channels);
}

int rve_run(rve_engine* engine, const uint8_t* image) {
    return guarded(-1, [&] {
        engine->engine.run({image, input_bytes(engine)});
        return 0;
    });
}

int rve_output_count(const rve_engine* engine) { return engine->engine.output_count(); }

const float* rve_output(const rve_engine* engine, int index, int* height, int* width, int* channels) {
    write_shape(engine->engine.output_shape(index), height, width, channels);
    return engine->engine.output(index).data();
}

size_t rve_memory(const rve_engine* engine, int shared) {
    return shared ? engine->engine.memory() : engine->engine.memory_unshared();
}

int rve_memory_plan(const rve_engine* engine, double* blocks, int room) {
    const auto plan = engine->engine.memory_plan();
    const int count = std::min(static_cast<int>(plan.size()), room);
    for (int k = 0; k < count; k++) {
        *blocks++ = static_cast<double>(plan[k].offset);
        *blocks++ = static_cast<double>(plan[k].size);
        *blocks++ = plan[k].first_step;
        *blocks++ = plan[k].last_step;
    }
    return count;
}

int rve_step_count(const rve_engine* engine) { return engine->engine.step_count(); }

int rve_activity(const rve_engine* engine, int step, float* activity, int* height, int* width) {
    return guarded(-1, [&] {
        const rve::Shape& shape = engine->engine.step_shape(step);
        *height = shape.height;
        *width = shape.width;
        if (activity) {
            const auto values = engine->engine.activity(step);
            std::copy(values.begin(), values.end(), activity);
        }
        return 0;
    });
}

float rve_place_photo(const rve_engine* engine, const uint8_t* photo, int width, int height, uint8_t* image) {
    return guarded(-1.0f, [&] {
        const std::size_t size = std::size_t(width) * height * 4;
        const rve::Placement placement = rve::place_photo({photo, size}, width, height, engine->engine.input_shape());
        std::copy(placement.image.begin(), placement.image.end(), image);
        return placement.scale;
    });
}

int rve_find_boxes(const rve_engine* engine, float scale, float least_score, float most_overlap, float* boxes, int room) {
    const auto found = rve::find_boxes(engine->engine, scale, least_score, most_overlap);
    const int count = std::min(static_cast<int>(found.size()), room);
    for (int k = 0; k < count; k++, boxes += 6) {
        const rve::Box& box = found[k];
        std::copy_n(std::initializer_list<float>{box.left, box.top, box.right, box.bottom, box.score, float(box.kind)}.begin(), 6, boxes);
    }
    return count;
}

}  // extern "C"
