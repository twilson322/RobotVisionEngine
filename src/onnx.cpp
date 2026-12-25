#include <algorithm>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>

#include "graph.h"

namespace rve {
namespace {

[[noreturn]] void refuse(const std::string& reason) { throw std::runtime_error("ONNX: " + reason); }

/* One field of a protocol buffer message. */
struct Field {
    int number = 0;
    std::uint64_t whole = 0;
    std::span<const std::uint8_t> bytes;

    std::string text() const { return {bytes.begin(), bytes.end()}; }
};

class Message {
public:
    explicit Message(std::span<const std::uint8_t> bytes) : rest_(bytes) {}

    std::optional<Field> next() {
        if (rest_.empty()) return std::nullopt;
        const std::uint64_t key = varint();
        Field field{static_cast<int>(key >> 3), 0, {}};
        switch (key & 7) {
            case 0: field.whole = varint(); break;
            case 1: field.bytes = take(8); break;
            case 2: field.bytes = take(varint()); break;
            case 5: field.bytes = take(4); break;
            default: refuse("unknown field type");
        }
        return field;
    }

    std::uint64_t varint() {
        std::uint64_t value = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            const std::uint8_t byte = take(1)[0];
            value |= std::uint64_t(byte & 0x7f) << shift;
            if (!(byte & 0x80)) return value;
        }
        refuse("a number is too long");
    }

    bool empty() const { return rest_.empty(); }

private:
    std::span<const std::uint8_t> take(std::uint64_t count) {
        if (count > rest_.size()) refuse("the file ends too early");
        const auto taken = rest_.first(count);
        rest_ = rest_.subspan(count);
        return taken;
    }

    std::span<const std::uint8_t> rest_;
};

struct Constant {
    std::vector<std::int64_t> size;
    std::vector<float> reals;
    std::vector<std::int64_t> wholes;
};

struct Node {
    std::string type;
    std::vector<std::string> inputs, outputs;
    std::map<std::string, std::vector<std::int64_t>> wholes;

    std::int64_t setting(const std::string& name, std::int64_t otherwise) const {
        const auto found = wholes.find(name);
        return found == wholes.end() || found->second.empty() ? otherwise : found->second[0];
    }
};

std::vector<std::int64_t> packed(const Field& field) {
    if (field.bytes.empty()) return {static_cast<std::int64_t>(field.whole)};
    std::vector<std::int64_t> values;
    for (Message list(field.bytes); !list.empty();) values.push_back(static_cast<std::int64_t>(list.varint()));
    return values;
}

template <class To>
std::vector<To> copied(std::span<const std::uint8_t> bytes) {
    std::vector<To> values(bytes.size() / sizeof(To));
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(To));
    return values;
}

std::pair<std::string, Constant> read_constant(std::span<const std::uint8_t> bytes) {
    enum { kSize = 1, kType = 2, kFloats = 4, kWholes = 7, kName = 8, kRaw = 9 };
    constexpr int kFloatType = 1, kWholeType = 7;
    Constant constant;
    std::string name;
    std::span<const std::uint8_t> raw;
    std::uint64_t type = 0;
    for (Message message(bytes); const auto field = message.next();) switch (field->number) {
            case kSize: for (auto n : packed(*field)) constant.size.push_back(n); break;
            case kType: type = field->whole; break;
            case kFloats: constant.reals = copied<float>(field->bytes); break;
            case kWholes: for (auto n : packed(*field)) constant.wholes.push_back(n); break;
            case kName: name = field->text(); break;
            case kRaw: raw = field->bytes; break;
        }
    if (!raw.empty() && type == kFloatType) constant.reals = copied<float>(raw);
    if (!raw.empty() && type == kWholeType) constant.wholes = copied<std::int64_t>(raw);
    return {name, constant};
}

Node read_node(std::span<const std::uint8_t> bytes) {
    enum { kInput = 1, kOutput = 2, kType = 4, kAttribute = 5 };
    enum { kName = 1, kWhole = 3, kWholes = 8 };
    Node node;
    for (Message message(bytes); const auto field = message.next();) switch (field->number) {
            case kInput: node.inputs.push_back(field->text()); break;
            case kOutput: node.outputs.push_back(field->text()); break;
            case kType: node.type = field->text(); break;
            case kAttribute: {
                std::string name;
                std::vector<std::int64_t> values;
                for (Message part(field->bytes); const auto entry = part.next();) {
                    if (entry->number == kName) name = entry->text();
                    if (entry->number == kWhole) values = {static_cast<std::int64_t>(entry->whole)};
                    if (entry->number == kWholes)
                        for (auto n : packed(*entry)) values.push_back(n);
                }
                node.wholes[name] = values;
            }
        }
    return node;
}

struct Model {
    std::vector<Node> nodes;
    std::map<std::string, Constant> constants;
    std::vector<std::string> outputs;
    std::string input;
    Shape input_shape;
};

void read_input(std::span<const std::uint8_t> bytes, Model& model) {
    std::string name;
    std::vector<int> size;
    for (Message message(bytes); const auto field = message.next();) {
        if (field->number == 1) name = field->text();
        if (field->number != 2) continue;
        for (Message type(field->bytes); const auto tensor = type.next();)
            for (Message parts(tensor->bytes); const auto part = parts.next();)
                if (part->number == 2)
                    for (Message sizes(part->bytes); const auto one = sizes.next();)
                        for (Message value(one->bytes); const auto entry = value.next();)
                            if (entry->number == 1) size.push_back(static_cast<int>(entry->whole));
    }
    if (model.constants.contains(name)) return;
    if (size.size() != 4) refuse("the input has to be a batch of images");
    model.input = name;
    model.input_shape = {size[2], size[3], size[1]};
}

std::string read_name(std::span<const std::uint8_t> bytes) {
    for (Message message(bytes); const auto field = message.next();)
        if (field->number == 1) return field->text();
    return {};
}

Model read_model(std::span<const std::uint8_t> file) {
    enum { kGraph = 7, kNode = 1, kConstant = 5, kInput = 11, kOutput = 12 };
    Model model;
    std::vector<std::span<const std::uint8_t>> inputs;
    for (Message message(file); const auto field = message.next();) {
        if (field->number != kGraph) continue;
        for (Message graph(field->bytes); const auto part = graph.next();) {
            if (part->number == kNode) model.nodes.push_back(read_node(part->bytes));
            if (part->number == kConstant) model.constants.insert(read_constant(part->bytes));
            if (part->number == kInput) inputs.push_back(part->bytes);
            if (part->number == kOutput) model.outputs.push_back(read_name(part->bytes));
        }
    }
    for (const auto input : inputs) read_input(input, model);
    return model;
}

/* Turns the nodes into fewer and larger steps while it copies them. */
class Builder {
public:
    explicit Builder(const Model& model) : model_(model) {
        for (const Node& node : model.nodes)
            for (const std::string& input : node.inputs) readers_[input].push_back(&node);
        graph_.input = add_tensor(model.input, model.input_shape);
    }

    Graph build() {
        for (const Node& node : model_.nodes) {
            if (done_.contains(&node)) continue;
            if (node.type == "Conv") convolve(node);
            else if (node.type == "Slice") focus(node);
            else if (node.type == "Concat") join(node);
            else if (node.type == "Add") two_inputs(node);
            else if (node.type == "MaxPool") pool(node);
            else if (node.type == "Resize") enlarge(node);
            else if (node.type != "Reshape" && node.type != "Transpose") refuse("no step for " + node.type);
        }
        if (graph_.outputs.empty())
            for (const std::string& name : model_.outputs)
                if (names_.contains(name)) graph_.outputs.push_back(find(name));
        if (graph_.outputs.empty()) graph_.outputs = {graph_.steps.back().output};
        // Outputs are never rounded, so no step could go on with one.
        for (const Step& step : graph_.steps)
            for (int input : step.inputs)
                if (graph_.is_output(input)) refuse("another step reads the output " + graph_.tensors[input].name);
        return std::move(graph_);
    }

private:
    int add_tensor(const std::string& name, Shape shape) {
        graph_.tensors.push_back({name, shape, {}});
        return names_[name] = static_cast<int>(graph_.tensors.size()) - 1;
    }

    int find(const std::string& name) const {
        const auto found = names_.find(name);
        if (found == names_.end()) refuse("nothing makes " + name);
        return found->second;
    }

    const Constant& constant(const std::string& name) const {
        const auto found = model_.constants.find(name);
        if (found == model_.constants.end()) refuse(name + " has to be a constant");
        return found->second;
    }

    const Node* only_reader(const std::string& name, const std::string& type) const {
        const auto found = readers_.find(name);
        if (found == readers_.end() || found->second.size() != 1) return nullptr;
        return found->second[0]->type == type ? found->second[0] : nullptr;
    }

    const Shape& shape_of(const Step& step) const { return graph_.tensors[step.inputs[0]].shape; }

    void finish(Step step, const std::string& output, int channels) {
        step.output = add_tensor(output, shape_after(step, shape_of(step), channels));
        graph_.steps.push_back(std::move(step));
    }

    Step begin(Kind kind, const Node& node, std::size_t inputs) const {
        Step step;
        step.kind = kind;
        for (std::size_t k = 0; k < inputs; k++) step.inputs.push_back(find(node.inputs[k]));
        return step;
    }

    static void read_window(const Node& node, Step& step) {
        const auto of = [&](const char* name) {
            const auto found = node.wholes.find(name);
            return found == node.wholes.end() ? std::vector<std::int64_t>{} : found->second;
        };
        const auto all_equal = [](const auto& list) {
            return std::all_of(list.begin(), list.end(), [&](auto n) { return n == list[0]; });
        };
        for (const char* name : {"kernel_shape", "strides", "pads", "dilations"})
            if (!all_equal(of(name))) refuse("windows have to be square");
        if (node.setting("dilations", 1) != 1) refuse("windows have to be solid");
        step.kernel = static_cast<int>(node.setting("kernel_shape", 1));
        step.stride = static_cast<int>(node.setting("strides", 1));
        step.padding = static_cast<int>(node.setting("pads", 0));
    }

    /* A convolution and the curve after it become one step. */
    void convolve(const Node& node) {
        Step step = begin(Kind::Convolve, node, 1);
        read_window(node, step);
        const Constant& weights = constant(node.inputs[1]);
        const int outputs = static_cast<int>(weights.size[0]);
        const int inputs = static_cast<int>(weights.size[1]);
        const auto groups = node.setting("group", 1);
        step.depthwise = groups > 1;
        if (step.depthwise && (groups != outputs || inputs != 1)) refuse("groups have to be one channel wide");

        const int area = step.kernel * step.kernel;
        step.weights.resize(weights.reals.size());
        for (int o = 0; o < outputs; o++)
            for (int i = 0; i < inputs; i++)
                for (int p = 0; p < area; p++)
                    step.weights[(o * area + p) * inputs + i] = weights.reals[(o * inputs + i) * area + p];
        step.bias = node.inputs.size() > 2 ? constant(node.inputs[2]).reals : std::vector<float>(outputs);

        std::string output = node.outputs[0];
        if (const auto silu = silu_after(output)) {
            step.curve = Curve::Silu;
            output = *silu;
        } else if (const Node* sigmoid = only_reader(output, "Sigmoid"); sigmoid && only_reader(sigmoid->outputs[0], "Concat")) {
            step.curve = Curve::Sigmoid;
            done_.insert(sigmoid);
            output = sigmoid->outputs[0];
        }
        finish(std::move(step), output, outputs);
    }

    /* SiLU is x * sigmoid(x), so two nodes read the same x. */
    std::optional<std::string> silu_after(const std::string& name) {
        const auto found = readers_.find(name);
        if (found == readers_.end() || found->second.size() != 2) return std::nullopt;
        const Node *first = found->second[0], *second = found->second[1];
        if (first->type != "Sigmoid") std::swap(first, second);
        if (first->type != "Sigmoid" || only_reader(first->outputs[0], "Mul") != second) return std::nullopt;
        done_.insert({first, second});
        return second->outputs[0];
    }

    /* Eight slices and a join that move every 2 x 2 block of pixels into the channels. */
    void focus(const Node& node) {
        std::vector<const Node*> slices;
        std::set<std::string> made;
        const Node* join = nullptr;
        for (const Node* reader : readers_.at(node.inputs[0])) {
            const Node* second = reader->type == "Slice" ? only_reader(reader->outputs[0], "Slice") : nullptr;
            join = second ? only_reader(second->outputs[0], "Concat") : nullptr;
            if (!join) refuse("slices are only known as a focus");
            slices.insert(slices.end(), {reader, second});
        }
        if (slices.size() != 8 || join->inputs.size() != 4) refuse("slices are only known as a focus");
        done_.insert(slices.begin(), slices.end());
        done_.insert(join);
        Step step = begin(Kind::Focus, node, 1);
        step.stride = 2;
        const int channels = shape_of(step).channels * 4;
        finish(std::move(step), join->outputs[0], channels);
    }

    /* The last joins only arrange the answers for the reader, so their parts are the outputs. */
    void join(const Node& node) {
        if (std::any_of(node.inputs.begin(), node.inputs.end(), [&](auto& name) { return !names_.contains(name); })) return;
        if (only_reader(node.outputs[0], "Reshape")) {
            for (const std::string& input : node.inputs) graph_.outputs.push_back(find(input));
            return;
        }
        if (node.setting("axis", 1) != 1) refuse("only channels can be joined");
        Step step = begin(Kind::Join, node, node.inputs.size());
        int channels = 0;
        for (int input : step.inputs) channels += graph_.tensors[input].shape.channels;
        finish(std::move(step), node.outputs[0], channels);
    }

    void two_inputs(const Node& node) {
        Step step = begin(Kind::Add, node, 2);
        const Shape shape = shape_of(step);
        if (shape != graph_.tensors[step.inputs[1]].shape) refuse("sums need equal shapes");
        finish(std::move(step), node.outputs[0], shape.channels);
    }

    void pool(const Node& node) {
        Step step = begin(Kind::Pool, node, 1);
        read_window(node, step);
        if (step.stride != 1 || step.kernel != 2 * step.padding + 1) refuse("pools have to keep the size");
        const int channels = shape_of(step).channels;
        finish(std::move(step), node.outputs[0], channels);
    }

    void enlarge(const Node& node) {
        const auto factors = constant(node.inputs[2]).reals;
        if (factors != std::vector<float>{1, 1, 2, 2}) refuse("images can only be doubled");
        Step step = begin(Kind::Enlarge, node, 1);
        const int channels = shape_of(step).channels;
        finish(std::move(step), node.outputs[0], channels);
    }

    const Model& model_;
    Graph graph_;
    std::map<std::string, int> names_;
    std::map<std::string, std::vector<const Node*>> readers_;
    std::set<const Node*> done_;
};

}  // namespace

Shape shape_after(const Step& step, const Shape& in, int channels) {
    const auto along = [&](int size) {
        switch (step.kind) {
            case Kind::Focus: return size / 2;
            case Kind::Enlarge: return size * 2;
            default: return (size + 2 * step.padding - step.kernel) / step.stride + 1;
        }
    };
    return {along(in.height), along(in.width), channels};
}

void resize(Graph& graph, int height, int width) {
    constexpr int kCoarsest = 32;  // pixels of the input for one pixel in the smallest tensors
    if (height < kCoarsest || width < kCoarsest || height % kCoarsest || width % kCoarsest)
        throw std::invalid_argument("the size of the input has to be a multiple of 32");
    Shape& input = graph.tensors[graph.input].shape;
    input = {height, width, input.channels};
    for (const Step& step : graph.steps) {
        Shape& out = graph.tensors[step.output].shape;
        out = shape_after(step, graph.tensors[step.inputs[0]].shape, out.channels);
    }
}

Graph read_onnx(std::span<const std::uint8_t> file) {
    const Model model = read_model(file);
    return Builder(model).build();
}

}  // namespace rve
