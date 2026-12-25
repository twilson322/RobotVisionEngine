#include "detect.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rve {
namespace {

constexpr std::uint8_t kGray = 114;  // the color around the photos that YOLOX was trained on

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

float overlap(const Box& a, const Box& b) {
    const float width = std::min(a.right, b.right) - std::max(a.left, b.left);
    const float height = std::min(a.bottom, b.bottom) - std::max(a.top, b.top);
    if (width <= 0.0f || height <= 0.0f) return 0.0f;
    const auto area = [](const Box& box) { return (box.right - box.left) * (box.bottom - box.top); };
    return width * height / (area(a) + area(b) - width * height);
}

/* The boxes of one grid. The network gives each cell a corner, a size, a chance that something is there, and a chance
   for each kind of object. */
void read_grid(const Engine& engine, int first_output, float scale, float least_score, std::vector<Box>& boxes) {
    const Shape& grid = engine.output_shape(first_output);
    const Shape& kinds = engine.output_shape(first_output + 2);
    const float cell = static_cast<float>(engine.input_shape().height) / static_cast<float>(grid.height);
    const float *place = engine.output(first_output).data(), *there = engine.output(first_output + 1).data();
    const float* kind = engine.output(first_output + 2).data();
    for (int y = 0; y < grid.height; y++)
        for (int x = 0; x < grid.width; x++, place += 4, there++, kind += kinds.channels) {
            const float chance = sigmoid(*there);
            if (chance < least_score) continue;
            const float middle_x = (place[0] + x) * cell / scale, middle_y = (place[1] + y) * cell / scale;
            const float half_width = std::exp(place[2]) * cell / scale / 2, half_height = std::exp(place[3]) * cell / scale / 2;
            for (int k = 0; k < kinds.channels; k++) {
                const float score = chance * sigmoid(kind[k]);
                if (score < least_score) continue;
                boxes.push_back({middle_x - half_width, middle_y - half_height, middle_x + half_width,
                                 middle_y + half_height, score, k});
            }
        }
}

}  // namespace

Placement place_photo(std::span<const std::uint8_t> photo, int width, int height, const Shape& input) {
    if (photo.size() != std::size_t(width) * height * 4) throw std::invalid_argument("the photo has another size");
    Placement placement;
    placement.scale = std::min(float(input.height) / height, float(input.width) / width);
    placement.image.assign(std::size_t(input.height) * input.width * 3, kGray);
    const int new_width = std::min(int(width * placement.scale), input.width);
    const int new_height = std::min(int(height * placement.scale), input.height);
    const float step_x = float(width) / new_width, step_y = float(height) / new_height;
    for (int y = 0; y < new_height; y++) {
        const float from_y = std::clamp((y + 0.5f) * step_y - 0.5f, 0.0f, float(height - 1));
        const int above = int(from_y), below = std::min(above + 1, height - 1);
        const float down = from_y - above;
        for (int x = 0; x < new_width; x++) {
            const float from_x = std::clamp((x + 0.5f) * step_x - 0.5f, 0.0f, float(width - 1));
            const int left = int(from_x), right = std::min(left + 1, width - 1);
            const float across = from_x - left;
            for (int c = 0; c < 3; c++) {
                const auto at = [&](int py, int px) { return float(photo[(std::size_t(py) * width + px) * 4 + c]); };
                const float top = at(above, left) * (1 - across) + at(above, right) * across;
                const float bottom = at(below, left) * (1 - across) + at(below, right) * across;
                // The network was trained on blue, green, red.
                placement.image[(std::size_t(y) * input.width + x) * 3 + 2 - c] =
                    static_cast<std::uint8_t>(top * (1 - down) + bottom * down + 0.5f);
            }
        }
    }
    return placement;
}

std::vector<Box> find_boxes(const Engine& engine, float scale, float least_score, float most_overlap) {
    std::vector<Box> boxes, kept;
    for (int k = 0; k + 2 < engine.output_count(); k += 3) read_grid(engine, k, scale, least_score, boxes);
    std::stable_sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) { return a.score > b.score; });
    for (const Box& box : boxes) {
        const bool is_new = std::none_of(kept.begin(), kept.end(), [&](const Box& other) {
            return other.kind == box.kind && overlap(other, box) > most_overlap;
        });
        if (is_new) kept.push_back(box);
    }
    return kept;
}

}  // namespace rve
