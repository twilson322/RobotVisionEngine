#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "program.h"

namespace rve {

struct Options {
    int threads = 1;
    /* Lets tensors that are never needed together use the same memory. */
    bool share = true;
    /* Runs the plain C++ loops, to check the others. */
    bool portable = false;
};

class Engine {
public:
    explicit Engine(const Program& program, Options options = {});
    ~Engine();

    const Shape& input_shape() const;
    void run(std::span<const std::uint8_t> image);

    int output_count() const;
    const Shape& output_shape(int index) const;
    std::span<const float> output(int index) const;

    int step_count() const;
    /* How strongly each pixel of a step's result reacts, on average over its channels. Only for engines that do not share
       memory. */
    std::vector<float> activity(int step) const;
    const Shape& step_shape(int step) const;

    /* Which bytes are in use, and from which step to which. */
    struct Block {
        std::size_t offset, size;
        int first_step, last_step;
    };
    std::span<const Block> memory_plan() const;
    std::size_t memory() const;           // bytes for all tensors
    std::size_t memory_unshared() const;  // the same without sharing
    static const char* processor();

    class Body;

private:
    std::unique_ptr<Body> body_;
};

}  // namespace rve
