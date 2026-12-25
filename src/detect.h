#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "engine.h"

namespace rve {

struct Box {
    float left, top, right, bottom;  // pixels of the photo
    float score;
    int kind;
};

/* How a photo was placed on the square input: made smaller by `scale`, in the top left corner. */
struct Placement {
    std::vector<std::uint8_t> image;
    float scale = 1.0f;
};

/* `photo` has 4 bytes for each pixel: red, green, blue and one that is ignored. */
Placement place_photo(std::span<const std::uint8_t> photo, int width, int height, const Shape& input);

/* Reads the boxes from the answers of a YOLOX network, best first. */
std::vector<Box> find_boxes(const Engine& engine, float scale, float least_score, float most_overlap);

}  // namespace rve
