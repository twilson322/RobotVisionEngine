#include "engine.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

#include "kernels.h"
#include "team.h"

namespace rve {
namespace {

constexpr int kSlack = 64;  // bytes that vectors may read past the end of a tensor
constexpr int kRows = 4;    // rows that a thread takes at once
constexpr int kChunk = 24;  // pixels that go through the kernels at once

/* Where a tensor lives. Parts of a join can live inside of it, so pixels may be further apart than their channels. */
struct Place {
    int home = -1;      // the tensor that owns the memory
    int channel = 0;    // first channel inside of it
    int between = 0;    // bytes from one pixel to the next
    std::size_t offset = 0;
};

/* Parts of a join are written right where the join needs them. */
std::vector<Place> place_tensors(const Graph& graph) {
    std::vector<Place> places(graph.tensors.size());
    for (std::size_t t = 0; t < places.size(); t++) places[t].home = static_cast<int>(t);
    for (const Step& step : graph.steps) {
        if (step.kind != Kind::Join) continue;
        int channel = 0;
        for (int input : step.inputs) {
            const bool is_free = places[input].home == input && input != graph.input && !graph.is_output(input);
            const bool repeats = std::count(step.inputs.begin(), step.inputs.end(), input) > 1;
            if (is_free && !repeats) places[input] = {step.output, channel, 0, 0};
            channel += graph.tensors[input].shape.channels;
        }
    }
    for (Place& place : places)
        while (places[place.home].home != place.home) {
            place.channel += places[place.home].channel;
            place.home = places[place.home].home;
        }
    for (Place& place : places) place.between = graph.tensors[place.home].shape.channels;
    return places;
}

struct Memory {
    std::vector<Place> places;
    std::size_t size = 0, unshared = 0;
    std::vector<Engine::Block> blocks;
};

/* Gives every tensor a place. Tensors that are never needed at the same time may use the same bytes. The largest ones
   choose first, and each takes the lowest free spot. */
Memory plan_memory(const Graph& graph, bool share) {
    struct Block {
        int tensor;
        std::size_t size, offset = 0;
        int first, last;
    };
    Memory memory{place_tensors(graph), 0, 0, {}};
    const int steps = static_cast<int>(graph.steps.size());
    std::vector<Block> blocks(graph.tensors.size());
    for (std::size_t t = 0; t < blocks.size(); t++) {
        const Shape& shape = graph.tensors[t].shape;
        const std::size_t size = std::size_t(shape.height) * shape.width * shape.channels + kSlack;
        blocks[t] = {static_cast<int>(t), (size + 63) / 64 * 64, 0, steps, -1};
    }
    const auto use = [&](int tensor, int step) {
        Block& block = blocks[memory.places[tensor].home];
        block.first = std::min(block.first, step);
        block.last = std::max(block.last, step);
    };
    use(graph.input, 0);
    for (int s = 0; s < steps; s++) {
        for (int input : graph.steps[s].inputs) use(input, s);
        if (!graph.is_output(graph.steps[s].output)) use(graph.steps[s].output, s);
    }
    std::erase_if(blocks, [](const Block& block) { return block.last < 0; });
    std::stable_sort(blocks.begin(), blocks.end(), [](auto& a, auto& b) { return a.size > b.size; });

    std::vector<Block> placed;
    for (Block& block : blocks) {
        for (const Block& other : placed) {  // sorted by offset
            const bool together = !share || (block.first <= other.last && other.first <= block.last);
            if (!together) continue;
            if (block.offset + block.size <= other.offset) break;
            block.offset = std::max(block.offset, other.offset + other.size);
        }
        const auto spot = std::upper_bound(placed.begin(), placed.end(), block,
                                           [](auto& a, auto& b) { return a.offset < b.offset; });
        placed.insert(spot, block);
        memory.size = std::max(memory.size, block.offset + block.size);
        memory.unshared += block.size;
        memory.places[block.tensor].offset = block.offset;
        memory.blocks.push_back({block.offset, block.size, block.first, block.last});
    }
    for (Place& place : memory.places) place.offset = memory.places[place.home].offset;
    return memory;
}

}  // namespace

class Engine::Body {
public:
    Body(const Program& program, Options options)
        : graph(program.graph), memory(plan_memory(graph, options.share)), team(options.threads), storage(memory.size),
          real(graph.tensors.size()) {
        for (int output : graph.outputs) {
            const Shape& shape = graph.tensors[output].shape;
            real[output].resize(std::size_t(shape.height) * shape.width * shape.channels);
        }
    }
    virtual ~Body() = default;

    /* Makes one row of the output of a step. */
    virtual void make(int step, int y, std::uint8_t* to, int width, int worker) = 0;

    std::uint8_t* pixel(int tensor, int y, int x) {
        const Place& place = memory.places[tensor];
        const std::size_t index = std::size_t(y) * graph.tensors[tensor].shape.width + x;
        return storage.data() + place.offset + index * place.between + place.channel;
    }

    bool is_already_there(const Step& step) const {
        if (step.kind != Kind::Join) return false;
        const Place& whole = memory.places[step.output];
        int channel = whole.channel;
        for (int input : step.inputs) {
            if (memory.places[input].home != whole.home || memory.places[input].channel != channel) return false;
            channel += graph.tensors[input].shape.channels;
        }
        return true;
    }

    void run(std::span<const std::uint8_t> image) {
        const Shape& in = graph.tensors[graph.input].shape;
        if (image.size() != std::size_t(in.height) * in.width * in.channels)
            throw std::invalid_argument("the image has another size than the network");
        std::copy(image.begin(), image.end(), pixel(graph.input, 0, 0));
        for (std::size_t s = 0; s < graph.steps.size(); s++) {
            const Step& step = graph.steps[s];
            if (is_already_there(step)) continue;
            const int width = graph.tensors[step.output].shape.width, height = graph.tensors[step.output].shape.height;
            team.each((height + kRows - 1) / kRows, [&](int part, int worker) {
                for (int y = part * kRows; y < std::min((part + 1) * kRows, height); y++)
                    make(static_cast<int>(s), y, pixel(step.output, y, 0), width, worker);
            });
        }
    }

    const Graph graph;
    const Memory memory;
    Team team;
    std::vector<std::uint8_t> storage;
    std::vector<std::vector<float>> real;  // the outputs
};

namespace {

/* The weights of one convolution, in the order in which the kernels read them. */
template <class Isa>
struct Packed {
    std::vector<typename Isa::Weight> mix;
    std::vector<std::int16_t> filter;
    std::vector<std::int32_t> bias;
    kernels::Finish finish;
    int groups = 0, panels = 0, row = 0;
};

template <class Isa>
Packed<Isa> pack(const Step& step, const Program::Mix& mix, const Tensor& input, const Tensor& output) {
    constexpr int kPanel = kernels::kPanel<Isa>;
    const Shape &in = input.shape, &out = output.shape;
    const int window = step.kernel * step.kernel;
    const int inputs = step.depthwise ? 1 : in.channels;
    const auto weight = [&](int o, int w, int i) { return mix.weights[(std::size_t(o) * window + w) * inputs + i]; };
    Packed<Isa> packed;
    packed.panels = (out.channels + kPanel - 1) / kPanel;
    packed.row = packed.panels * kPanel;
    packed.bias.resize(packed.row);
    for (int o = 0; o < out.channels; o++) {
        std::int64_t from_zeros = 0;
        for (int w = 0; w < window; w++)
            for (int i = 0; i < inputs; i++)
                from_zeros += (input.scales[step.depthwise ? o : i].zero - Isa::kShift) * weight(o, w, i);
        packed.bias[o] = static_cast<std::int32_t>(mix.bias[o] - from_zeros);
    }
    packed.finish.steps = mix.steps;
    for (const Scale& scale : output.scales) {
        packed.finish.per_unit.push_back(1.0f / scale.step);
        packed.finish.zeros.push_back(scale.zero);
    }
    for (auto* list : {&packed.finish.steps, &packed.finish.per_unit, &packed.finish.zeros})
        list->resize(packed.row + kernels::kAtOnce);
    if (step.depthwise) {
        const int pairs = (window + 1) / 2;
        packed.filter.resize(std::size_t(packed.row) * pairs * 2);
        for (int o = 0; o < out.channels; o++) {
            const int lane = o % Isa::kLanes;
            std::int16_t* vector = packed.filter.data() + std::size_t(o - lane) * pairs * 2;
            for (int w = 0; w < window; w++) vector[(w / 2 * Isa::kLanes + lane) * 2 + w % 2] = weight(o, w, 0);
        }
        return packed;
    }
    packed.groups = (inputs + Isa::kGroup - 1) / Isa::kGroup;
    const std::size_t panel_size = std::size_t(window) * packed.groups * kPanel * Isa::kGroup;
    packed.mix.resize(panel_size * packed.panels);
    for (int o = 0; o < out.channels; o++)
        for (int w = 0; w < window; w++)
            for (int i = 0; i < inputs; i++) {
                const std::size_t group = std::size_t(w) * packed.groups + i / Isa::kGroup;
                const std::size_t place = (group * kPanel + o % kPanel) * Isa::kGroup + i % Isa::kGroup;
                packed.mix[o / kPanel * panel_size + place] = weight(o, w, i);
            }
    return packed;
}

}  // namespace

template <class Isa>
class EngineOn final : public Engine::Body {
public:
    EngineOn(const Program& program, Options options) : Body(program, options), rooms_(options.threads) {
        int longest_row = 0, largest_window = 1, most_inputs = 0;
        for (std::size_t s = 0; s < graph.steps.size(); s++) {
            const Step& step = graph.steps[s];
            packed_.emplace_back();
            sums_.push_back(step.kind == Kind::Add ? sum_of(step) : kernels::Sum{});
            if (step.kind != Kind::Convolve) continue;
            const Tensor& in = graph.tensors[step.inputs[0]];
            packed_[s] = pack<Isa>(step, program.mixes[s], in, graph.tensors[step.output]);
            longest_row = std::max(longest_row, packed_[s].row);
            largest_window = std::max(largest_window, step.kernel * step.kernel);
            most_inputs = std::max(most_inputs, in.shape.channels);
        }
        for (Room& room : rooms_) {
            room.sums.resize(std::size_t(longest_row) * kChunk + kernels::kAtOnce);
            room.points.resize(std::size_t(largest_window) * kChunk);
            room.outside.resize(most_inputs + kSlack);
        }
    }

    void make(int s, int y, std::uint8_t* to, int width, int worker) override {
        const Step& step = graph.steps[s];
        const int input = step.inputs[0], channels = graph.tensors[step.output].shape.channels;
        const int between = memory.places[step.output].between;
        switch (step.kind) {
            case Kind::Convolve: convolve(s, y, to, between, rooms_[worker]); return;
            case Kind::Focus: {
                const int part = graph.tensors[input].shape.channels;
                const std::uint8_t *upper = pixel(input, 2 * y, 0), *lower = pixel(input, 2 * y + 1, 0);
                for (int x = 0; x < width; x++, to += between, upper += 2 * part, lower += 2 * part)
                    for (int c = 0; c < part; c++) {
                        to[c] = upper[c];
                        to[part + c] = lower[c];
                        to[2 * part + c] = upper[part + c];
                        to[3 * part + c] = lower[part + c];
                    }
                return;
            }
            case Kind::Enlarge:
                for (int x = 0; x < width; x++, to += between) std::copy_n(pixel(input, y / 2, x / 2), channels, to);
                return;
            case Kind::Join: {
                for (int part : step.inputs) {
                    const int count = graph.tensors[part].shape.channels;
                    for (int x = 0; x < width; x++) std::copy_n(pixel(part, y, x), count, to + x * between);
                    to += count;
                }
                return;
            }
            case Kind::Add: add(s, y, to, between); return;
            case Kind::Pool: pool(step, y, to, between, rooms_[worker]); return;
        }
    }

private:
    struct Room {
        std::vector<std::int32_t> sums;
        std::vector<const std::uint8_t*> points;
        std::vector<std::uint8_t> outside;  // a pixel past the edge of the image
        std::vector<std::uint8_t> columns;
    };

    void convolve(int s, int y, std::uint8_t* to, int between, Room& room) {
        const Step& step = graph.steps[s];
        const Tensor& in = graph.tensors[step.inputs[0]];
        const Shape& out = graph.tensors[step.output].shape;
        const Packed<Isa>& packed = packed_[s];
        const int window = step.kernel * step.kernel;
        for (int c = 0; c < in.shape.channels; c++) room.outside[c] = in.scales[c].zero;
        float* answer = real[step.output].empty() ? nullptr : &real[step.output][std::size_t(y) * out.width * out.channels];
        for (int begin = 0; begin < out.width; begin += kChunk) {
            const int pixels = std::min(kChunk, out.width - begin);
            for (int p = 0; p < pixels; p++)
                for (int w = 0; w < window; w++) {
                    const int from_y = y * step.stride - step.padding + w / step.kernel;
                    const int from_x = (begin + p) * step.stride - step.padding + w % step.kernel;
                    const bool inside = from_y >= 0 && from_x >= 0 && from_y < in.shape.height && from_x < in.shape.width;
                    room.points[p * window + w] = inside ? pixel(step.inputs[0], from_y, from_x) : room.outside.data();
                }
            if (step.depthwise)
                kernels::filter<Isa>(room.points.data(), pixels, window, out.channels, packed.filter.data(), packed.bias.data(),
                                     room.sums.data(), packed.row);
            else
                kernels::mix<Isa>(room.points.data(), pixels, window, packed.groups, packed.panels, packed.mix.data(),
                                  packed.bias.data(), room.sums.data(), packed.row);
            for (int p = 0; p < pixels; p++) {
                const std::int32_t* sums = room.sums.data() + std::size_t(p) * packed.row;
                if (answer)
                    for (int c = 0; c < out.channels; c++) *answer++ = static_cast<float>(sums[c]) * packed.finish.steps[c];
                else if (step.curve == Curve::Silu)
                    kernels::finish<true>(sums, packed.finish, out.channels, to);
                else
                    kernels::finish<false>(sums, packed.finish, out.channels, to);
                to += between;
            }
        }
    }

    kernels::Sum sum_of(const Step& step) const {
        kernels::Sum sum;
        const auto &a = graph.tensors[step.inputs[0]].scales, &b = graph.tensors[step.inputs[1]].scales;
        const auto& out = graph.tensors[step.output].scales;
        for (std::size_t c = 0; c < out.size(); c++) {
            sum.first.push_back(a[c].step / out[c].step);
            sum.second.push_back(b[c].step / out[c].step);
            sum.rest.push_back(out[c].zero - a[c].zero * sum.first[c] - b[c].zero * sum.second[c]);
        }
        for (auto* list : {&sum.first, &sum.second, &sum.rest}) list->resize(out.size() + kernels::kAtOnce);
        return sum;
    }

    void add(int s, int y, std::uint8_t* to, int between) {
        const Step& step = graph.steps[s];
        const Shape& out = graph.tensors[step.output].shape;
        for (int x = 0; x < out.width; x++, to += between)
            kernels::add(pixel(step.inputs[0], y, x), pixel(step.inputs[1], y, x), sums_[s], out.channels, to);
    }

    static void keep_larger(std::uint8_t* __restrict best, const std::uint8_t* others, int count) {
        for (int c = 0; c < count; c++) best[c] = std::max(best[c], others[c]);
    }

    /* The largest number of a square is the largest of its columns, so the columns are done once for all pixels. */
    void pool(const Step& step, int y, std::uint8_t* to, int between, Room& room) {
        const Shape& in = graph.tensors[step.inputs[0]].shape;
        const int top = std::max(y - step.padding, 0), bottom = std::min(y - step.padding + step.kernel, in.height);
        room.columns.assign(std::size_t(in.width) * in.channels, 0);
        for (int row = top; row < bottom; row++)
            for (int x = 0; x < in.width; x++)
                keep_larger(&room.columns[std::size_t(x) * in.channels], pixel(step.inputs[0], row, x), in.channels);
        for (int x = 0; x < in.width; x++, to += between) {
            std::fill_n(to, in.channels, 0);
            const int left = std::max(x - step.padding, 0), right = std::min(x - step.padding + step.kernel, in.width);
            for (int k = left; k < right; k++)
                keep_larger(to, &room.columns[std::size_t(k) * in.channels], in.channels);
        }
    }

    std::vector<Packed<Isa>> packed_;
    std::vector<kernels::Sum> sums_;
    std::vector<Room> rooms_;
};

Engine::Engine(const Program& program, Options options) {
    if (options.portable) body_ = std::make_unique<EngineOn<kernels::Scalar>>(program, options);
    else body_ = std::make_unique<EngineOn<kernels::Native>>(program, options);
}
Engine::~Engine() = default;

const Shape& Engine::input_shape() const { return body_->graph.tensors[body_->graph.input].shape; }
void Engine::run(std::span<const std::uint8_t> image) { body_->run(image); }
int Engine::output_count() const { return static_cast<int>(body_->graph.outputs.size()); }
const Shape& Engine::output_shape(int index) const { return body_->graph.tensors[body_->graph.outputs.at(index)].shape; }
std::span<const float> Engine::output(int index) const { return body_->real[body_->graph.outputs.at(index)]; }
std::size_t Engine::memory() const { return body_->memory.size; }
std::size_t Engine::memory_unshared() const { return body_->memory.unshared; }
const char* Engine::processor() { return kernels::Native::kName; }

int Engine::step_count() const { return static_cast<int>(body_->graph.steps.size()); }
const Shape& Engine::step_shape(int step) const { return body_->graph.tensors[body_->graph.steps.at(step).output].shape; }
std::span<const Engine::Block> Engine::memory_plan() const { return body_->memory.blocks; }

std::vector<float> Engine::activity(int step) const {
    if (body_->memory.size < body_->memory.unshared) throw std::logic_error("tensors that share memory are gone after a run");
    const int tensor = body_->graph.steps.at(step).output;
    const Tensor& made = body_->graph.tensors[tensor];
    std::vector<float> activity;
    if (body_->graph.is_output(tensor)) throw std::invalid_argument("answers have no activity");
    for (int y = 0; y < made.shape.height; y++)
        for (int x = 0; x < made.shape.width; x++) {
            const std::uint8_t* bytes = body_->pixel(tensor, y, x);
            float sum = 0.0f;
            for (int c = 0; c < made.shape.channels; c++) sum += std::abs(bytes[c] - made.scales[c].zero) * made.scales[c].step;
            activity.push_back(sum / static_cast<float>(made.shape.channels));
        }
    return activity;
}

}  // namespace rve
