#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "graph.h"

namespace rve {

/* A graph whose numbers are bytes. This is what the engine runs and what a model file holds. */
struct Program {
    struct Mix {
        std::vector<std::int8_t> weights;  // output channel, window position, input channel
        std::vector<std::int32_t> bias;
        std::vector<float> steps;  // the value of one unit of the sums, for each output
    };
    Graph graph;            // its steps have no weights
    std::vector<Mix> mixes;  // one per step, empty unless it is a convolution
};

/* Asks for one example image after the other. Values are pixels from 0 to 255. */
using Examples = std::function<std::span<const float>(int index)>;

/* Runs the graph with floating point numbers and gives every tensor. */
std::vector<std::vector<float>> run_exactly(const Graph& graph, std::span<const float> image);

/* Picks a scale for every channel from what it does on the examples, then rounds the weights. */
Program quantize(Graph graph, const Examples& examples, int count);

std::vector<std::uint8_t> save(const Program& program);
Program load(std::span<const std::uint8_t> file);

}  // namespace rve
