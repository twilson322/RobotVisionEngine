/* Runs a model on a made-up photo and prints a number that depends on every bit of the answer.
   tools/same_bits.sh compares it between processors. */

#include <cstdio>
#include <fstream>
#include <iterator>

#include "../src/detect.h"

namespace {

std::uint64_t mix(std::uint64_t hash, std::span<const float> values) {
    const auto bytes = std::as_bytes(values);
    for (const std::byte byte : bytes) hash = (hash ^ std::to_integer<std::uint64_t>(byte)) * 0x100000001b3;
    return hash;
}

std::vector<std::uint8_t> made_up_photo(int width, int height) {
    std::vector<std::uint8_t> photo;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            for (int c = 0; c < 4; c++) photo.push_back(static_cast<std::uint8_t>((x * (c + 1) ^ y * 3) + x * y / 97));
    return photo;
}

}  // namespace

int main(int count, char** names) {
    if (count != 2) return std::fprintf(stderr, "usage: fingerprint <model>\n"), 1;
    std::ifstream file(names[1], std::ios::binary);
    const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(file)), {});
    rve::Engine engine(rve::load(bytes));
    constexpr int kWidth = 640, kHeight = 480;
    engine.run(rve::place_photo(made_up_photo(kWidth, kHeight), kWidth, kHeight, engine.input_shape()).image);
    std::uint64_t hash = 0xcbf29ce484222325;
    for (int k = 0; k < engine.output_count(); k++) hash = mix(hash, engine.output(k));
    std::printf("%016llx  %s\n", static_cast<unsigned long long>(hash), rve::Engine::processor());
}
