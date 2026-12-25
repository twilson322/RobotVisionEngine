#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "program.h"

namespace rve {

bool Graph::is_output(int tensor) const { return std::find(outputs.begin(), outputs.end(), tensor) != outputs.end(); }

float bend(Curve curve, float x) {
    const auto sigmoid = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
    switch (curve) {
        case Curve::None: return x;
        case Curve::Silu: return x * sigmoid(x);
        case Curve::Sigmoid: return sigmoid(x);
    }
    return x;
}

namespace {

std::size_t count_of(const Shape& shape) { return std::size_t(shape.height) * shape.width * shape.channels; }

/* Calls `visit(output pixel, input pixel, window position)` wherever the window touches the image. */
template <class Visit>
void for_window(const Step& step, const Shape& in, const Shape& out, Visit visit) {
    for (int y = 0; y < out.height; y++)
        for (int x = 0; x < out.width; x++)
            for (int w = 0; w < step.kernel * step.kernel; w++) {
                const int from_y = y * step.stride - step.padding + w / step.kernel;
                const int from_x = x * step.stride - step.padding + w % step.kernel;
                if (from_y >= 0 && from_x >= 0 && from_y < in.height && from_x < in.width)
                    visit(std::size_t(y) * out.width + x, std::size_t(from_y) * in.width + from_x, w);
            }
}

void convolve(const Step& step, const Shape& in, const Shape& out, const float* from, float* to) {
    const int inputs = in.channels, outputs = out.channels, window = step.kernel * step.kernel;
    for (std::size_t p = 0; p < count_of(out); p++) to[p] = step.bias[p % outputs];
    if (step.depthwise) {
        for_window(step, in, out, [&](std::size_t to_pixel, std::size_t from_pixel, int w) {
            const float* source = from + from_pixel * inputs;
            float* target = to + to_pixel * outputs;
            for (int c = 0; c < outputs; c++) target[c] += source[c] * step.weights[c * window + w];
        });
        return;
    }
    std::vector<float> by_input(step.weights.size());  // window position, input, output
    for (int o = 0; o < outputs; o++)
        for (int w = 0; w < window; w++)
            for (int i = 0; i < inputs; i++)
                by_input[(std::size_t(w) * inputs + i) * outputs + o] = step.weights[(std::size_t(o) * window + w) * inputs + i];
    for_window(step, in, out, [&](std::size_t to_pixel, std::size_t from_pixel, int w) {
        const float* source = from + from_pixel * inputs;
        float* __restrict target = to + to_pixel * outputs;
        const float* weights = by_input.data() + std::size_t(w) * inputs * outputs;
        for (int i = 0; i < inputs; i++, weights += outputs)
            for (int o = 0; o < outputs; o++) target[o] += source[i] * weights[o];
    });
}

void focus(const Shape& in, const Shape& out, const float* from, float* to) {
    for (int y = 0; y < out.height; y++)
        for (int x = 0; x < out.width; x++)
            for (int corner = 0; corner < 4; corner++) {
                const std::size_t pixel = std::size_t(2 * y + corner % 2) * in.width + 2 * x + corner / 2;
                to = std::copy_n(from + pixel * in.channels, in.channels, to);
            }
}

}  // namespace

std::vector<std::vector<float>> run_exactly(const Graph& graph, std::span<const float> image) {
    std::vector<std::vector<float>> values(graph.tensors.size());
    values[graph.input].assign(image.begin(), image.end());
    for (const Step& step : graph.steps) {
        const Shape &in = graph.tensors[step.inputs[0]].shape, &out = graph.tensors[step.output].shape;
        const std::vector<float>& from = values[step.inputs[0]];
        std::vector<float>& to = values[step.output];
        to.assign(count_of(out), 0.0f);
        switch (step.kind) {
            case Kind::Convolve:
                convolve(step, in, out, from.data(), to.data());
                for (float& value : to) value = bend(step.curve, value);
                break;
            case Kind::Focus: focus(in, out, from.data(), to.data()); break;
            case Kind::Join: {
                int channel = 0;
                for (int input : step.inputs) {
                    const int part = graph.tensors[input].shape.channels;
                    for (std::size_t p = 0; p < std::size_t(out.height) * out.width; p++)
                        std::copy_n(values[input].data() + p * part, part, to.data() + p * out.channels + channel);
                    channel += part;
                }
                break;
            }
            case Kind::Add:
                std::transform(from.begin(), from.end(), values[step.inputs[1]].begin(), to.begin(), std::plus<>());
                break;
            case Kind::Pool:
                std::fill(to.begin(), to.end(), -std::numeric_limits<float>::infinity());
                for_window(step, in, out, [&](std::size_t to_pixel, std::size_t from_pixel, int) {
                    for (int c = 0; c < in.channels; c++) {
                        float& best = to[to_pixel * in.channels + c];
                        best = std::max(best, from[from_pixel * in.channels + c]);
                    }
                });
                break;
            case Kind::Enlarge:
                for (int y = 0; y < out.height; y++)
                    for (int x = 0; x < out.width; x++)
                        std::copy_n(from.data() + (std::size_t(y / 2) * in.width + x / 2) * in.channels, in.channels,
                                    to.data() + (std::size_t(y) * out.width + x) * in.channels);
        }
    }
    return values;
}

namespace {

struct Range {
    float low = 0.0f, high = 0.0f;  // zero always has a byte of its own

    Scale scale() const {
        const float step = std::max(high - low, 1e-6f) / 255.0f;
        return {step, static_cast<std::uint8_t>(std::clamp(std::lround(-low / step), 0l, 255l))};
    }
};

/* What each channel of each tensor does on the examples. */
std::vector<std::vector<Range>> find_ranges(const Graph& graph, const Examples& examples, int count) {
    std::vector<std::vector<Range>> ranges;
    for (const Tensor& tensor : graph.tensors) ranges.emplace_back(tensor.shape.channels);
    for (int k = 0; k < count; k++) {
        const auto values = run_exactly(graph, examples(k));
        for (std::size_t t = 0; t < values.size(); t++)
            for (std::size_t v = 0; v < values[t].size(); v++) {
                Range& range = ranges[t][v % ranges[t].size()];
                range.low = std::min(range.low, values[t][v]);
                range.high = std::max(range.high, values[t][v]);
            }
    }
    return ranges;
}

/* Steps that only move bytes pass their scales on. */
void share_scales(Graph& graph) {
    for (const Step& step : graph.steps) {
        if (step.kind == Kind::Convolve || step.kind == Kind::Add) continue;
        std::vector<Scale> scales;
        const int copies = step.kind == Kind::Focus ? 4 : 1;
        for (int copy = 0; copy < copies; copy++)
            for (int input : step.inputs) {
                const std::vector<Scale>& part = graph.tensors[input].scales;
                scales.insert(scales.end(), part.begin(), part.end());
            }
        graph.tensors[step.output].scales = std::move(scales);
    }
}

/* The size of an input's step goes into its weight, so that all products of one output have the same unit. */
Program::Mix round_weights(const Step& step, const Graph& graph) {
    Program::Mix mix;
    const std::vector<Scale>& scales = graph.tensors[step.inputs[0]].scales;
    const int outputs = graph.tensors[step.output].shape.channels;
    const std::size_t per_output = step.weights.size() / outputs;
    const std::size_t inputs = step.depthwise ? 1 : scales.size();
    for (int o = 0; o < outputs; o++) {
        const auto weight = [&](std::size_t k) {
            return step.weights[o * per_output + k] * scales[step.depthwise ? o : k % inputs].step;
        };
        float largest = 1e-12f;
        for (std::size_t k = 0; k < per_output; k++) largest = std::max(largest, std::abs(weight(k)));
        const float unit = largest / 127.0f;
        for (std::size_t k = 0; k < per_output; k++)
            mix.weights.push_back(static_cast<std::int8_t>(std::lround(weight(k) / unit)));
        mix.bias.push_back(static_cast<std::int32_t>(std::lround(std::clamp(step.bias[o] / unit, -1e9f, 1e9f))));
        mix.steps.push_back(unit);
    }
    return mix;
}

}  // namespace

Program quantize(Graph graph, const Examples& examples, int count) {
    const auto ranges = find_ranges(graph, examples, count);
    for (std::size_t t = 0; t < graph.tensors.size(); t++)
        for (const Range& range : ranges[t]) graph.tensors[t].scales.push_back(range.scale());
    graph.tensors[graph.input].scales.assign(graph.tensors[graph.input].shape.channels, Scale{});  // pixels are bytes
    share_scales(graph);

    Program program;
    program.mixes.resize(graph.steps.size());
    for (std::size_t s = 0; s < graph.steps.size(); s++) {
        Step& step = graph.steps[s];
        if (step.kind != Kind::Convolve) continue;
        program.mixes[s] = round_weights(step, graph);
        step.weights.clear();
        step.bias.clear();
    }
    program.graph = std::move(graph);
    return program;
}

namespace {

constexpr std::uint32_t kMagic = 0x31455652;  // "RVE1"

/* Goes through a program in a fixed order, so that saving and loading can not disagree. */
template <class Stream>
void each_part(Stream& stream, Program& program) {
    Graph& graph = program.graph;
    stream.list(graph.tensors, [&](Tensor& tensor) {
        stream.value(tensor.shape);
        stream.list(tensor.scales, [&](Scale& scale) {
            stream.value(scale.step);
            stream.value(scale.zero);
        });
    });
    stream.value(graph.input);
    stream.list(graph.outputs, [&](int& output) { stream.value(output); });
    stream.list(graph.steps, [&](Step& step) {
        stream.value(step.kind);
        stream.list(step.inputs, [&](int& input) { stream.value(input); });
        for (int* number : {&step.output, &step.kernel, &step.stride, &step.padding}) stream.value(*number);
        stream.value(step.depthwise);
        stream.value(step.curve);
    });
    stream.list(program.mixes, [&](Program::Mix& mix) {
        stream.numbers(mix.weights);
        stream.numbers(mix.bias);
        stream.numbers(mix.steps);
    });
}

struct Writer {
    std::vector<std::uint8_t> bytes;

    template <class T>
    void value(const T& item) {
        const auto* from = reinterpret_cast<const std::uint8_t*>(&item);
        bytes.insert(bytes.end(), from, from + sizeof(T));
    }
    template <class T, class Each>
    void list(std::vector<T>& items, Each each) {
        value(static_cast<std::uint32_t>(items.size()));
        for (T& item : items) each(item);
    }
    template <class T>
    void numbers(const std::vector<T>& items) {
        value(static_cast<std::uint32_t>(items.size()));
        const auto* from = reinterpret_cast<const std::uint8_t*>(items.data());
        bytes.insert(bytes.end(), from, from + items.size() * sizeof(T));
    }
};

struct Reader {
    std::span<const std::uint8_t> rest;

    std::span<const std::uint8_t> take(std::size_t count) {
        if (count > rest.size()) throw std::runtime_error("the model file ends too early");
        const auto taken = rest.first(count);
        rest = rest.subspan(count);
        return taken;
    }
    template <class T>
    void value(T& item) { std::memcpy(&item, take(sizeof(T)).data(), sizeof(T)); }
    std::uint32_t count() {
        std::uint32_t number = 0;
        value(number);
        if (number > rest.size()) throw std::runtime_error("the model file is damaged");
        return number;
    }
    template <class T, class Each>
    void list(std::vector<T>& items, Each each) {
        items.resize(count());
        for (T& item : items) each(item);
    }
    template <class T>
    void numbers(std::vector<T>& items) {
        const std::uint32_t length = count();
        const auto from = take(length * sizeof(T));
        items.resize(length);
        if (length) std::memcpy(items.data(), from.data(), from.size());
    }
};

/* A model file can be damaged, so nothing in it is trusted before every number fits to the others. */
void check(const Program& program) {
    const auto require = [](bool holds) {
        if (!holds) throw std::runtime_error("the model file is damaged");
    };
    const Graph& graph = program.graph;
    const int count = static_cast<int>(graph.tensors.size());
    constexpr int kMostPixels = 1 << 14, kMostChannels = 1 << 12, kMostWindow = 64;
    std::vector<bool> made(graph.tensors.size());
    const auto exists = [&](int tensor) { return tensor >= 0 && tensor < count; };
    for (const Tensor& tensor : graph.tensors) {
        const Shape& shape = tensor.shape;
        require(shape.height > 0 && shape.width > 0 && shape.channels > 0);
        require(shape.height <= kMostPixels && shape.width <= kMostPixels && shape.channels <= kMostChannels);
        require(tensor.scales.size() == std::size_t(shape.channels));
        for (const Scale& scale : tensor.scales) require(scale.step > 0.0f && std::isfinite(scale.step));
    }
    require(exists(graph.input) && program.mixes.size() == graph.steps.size());
    made[graph.input] = true;
    for (std::size_t s = 0; s < graph.steps.size(); s++) {
        const Step& step = graph.steps[s];
        const std::size_t least = step.kind == Kind::Add || step.kind == Kind::Join ? 2 : 1;
        require(step.kind <= Kind::Enlarge && step.curve <= Curve::Sigmoid && step.inputs.size() >= least);
        for (int input : step.inputs) require(exists(input) && made[input]);
        require(exists(step.output) && !made[step.output]);
        made[step.output] = true;
        require(step.kernel > 0 && step.kernel <= kMostWindow && step.stride > 0 && step.stride <= kMostWindow);
        require(step.padding >= 0 && step.padding < step.kernel);
        const Shape &in = graph.tensors[step.inputs[0]].shape, &out = graph.tensors[step.output].shape;
        require(out == shape_after(step, in, out.channels));
        int channels = in.channels;
        if (step.kind == Kind::Focus) channels *= 4;
        for (std::size_t k = 1; k < step.inputs.size(); k++) {
            const Shape& other = graph.tensors[step.inputs[k]].shape;
            require(other.height == in.height && other.width == in.width);
            if (step.kind == Kind::Join) channels += other.channels;
            else require(other == in);
        }
        if (step.kind != Kind::Convolve) {
            require(channels == out.channels && !graph.is_output(step.output));
            continue;
        }
        const Program::Mix& mix = program.mixes[s];
        const std::size_t outputs = out.channels, inputs = step.depthwise ? 1 : in.channels;
        require(!step.depthwise || in.channels == out.channels);
        require(mix.weights.size() == outputs * step.kernel * step.kernel * inputs);
        require(mix.bias.size() == outputs && mix.steps.size() == outputs);
    }
    require(!graph.outputs.empty());
    for (int output : graph.outputs) require(exists(output) && made[output] && output != graph.input);
}

}  // namespace

std::vector<std::uint8_t> save(const Program& program) {
    Writer writer;
    writer.value(kMagic);
    Program copy = program;
    each_part(writer, copy);
    return writer.bytes;
}

Program load(std::span<const std::uint8_t> file) {
    Reader reader{file};
    std::uint32_t magic = 0;
    reader.value(magic);
    if (magic != kMagic) throw std::runtime_error("this is not a model file of this engine");
    Program program;
    each_part(reader, program);
    check(program);
    return program;
}

}  // namespace rve
