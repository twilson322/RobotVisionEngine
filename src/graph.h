#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace rve {

/* Images are stored row by row, with all channels of a pixel next to each other. */
struct Shape {
    int height = 0, width = 0, channels = 0;
    bool operator==(const Shape&) const = default;
};

/* A byte stands for value = step * (byte - zero). */
struct Scale {
    float step = 1.0f;
    std::uint8_t zero = 0;
};

enum class Kind : std::uint8_t { Convolve, Focus, Join, Add, Pool, Enlarge };
enum class Curve : std::uint8_t { None, Silu, Sigmoid };

struct Tensor {
    std::string name;
    Shape shape;
    std::vector<Scale> scales;  // one for each channel
};

struct Step {
    Kind kind = Kind::Convolve;
    std::vector<int> inputs;
    int output = -1;
    int kernel = 1, stride = 1, padding = 0;

    /* Only for Convolve. Weights go output channel, row, column, input channel. */
    bool depthwise = false;
    Curve curve = Curve::None;
    std::vector<float> weights;
    std::vector<float> bias;
};

struct Graph {
    std::vector<Tensor> tensors;
    std::vector<Step> steps;
    int input = -1;
    std::vector<int> outputs;  // these stay floating point

    bool is_output(int tensor) const;
};

/* The shape of what a step makes. */
Shape shape_after(const Step& step, const Shape& in, int channels);

/* Changes the size of the input. The weights do not depend on it. */
void resize(Graph& graph, int height, int width);

float bend(Curve curve, float x);

/* Reads the parts of the ONNX format that convolutional detectors use. */
Graph read_onnx(std::span<const std::uint8_t> file);

}  // namespace rve
