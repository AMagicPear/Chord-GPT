#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace chord_gpt::core {

struct NpyArrayF32 {
    std::vector<std::size_t> shape;
    std::vector<float> data;
};

inline NpyArrayF32 load_npy_f32(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open .npy file: " + path.string());
    }

    char magic[6];
    ifs.read(magic, 6);
    if (!ifs || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        throw std::runtime_error("Invalid .npy magic header: " + path.string());
    }

    uint8_t major = 0;
    uint8_t minor = 0;
    ifs.read(reinterpret_cast<char*>(&major), 1);
    ifs.read(reinterpret_cast<char*>(&minor), 1);

    uint32_t header_len = 0;
    if (major == 1) {
        uint16_t len16 = 0;
        ifs.read(reinterpret_cast<char*>(&len16), 2);
        header_len = len16;
    } else if (major == 2 || major == 3) {
        ifs.read(reinterpret_cast<char*>(&header_len), 4);
    } else {
        throw std::runtime_error("Unsupported .npy version in: " + path.string());
    }

    std::string header(header_len, '\0');
    ifs.read(header.data(), static_cast<std::streamsize>(header_len));
    if (!ifs) {
        throw std::runtime_error("Truncated .npy header: " + path.string());
    }

    if (header.find("'<f4'") == std::string::npos && header.find("\"<f4\"") == std::string::npos &&
        header.find("'float32'") == std::string::npos) {
        throw std::runtime_error("Expected float32 (<f4) .npy file: " + path.string());
    }
    if (header.find("'fortran_order': True") != std::string::npos) {
        throw std::runtime_error("Fortran-order .npy files are not supported: " + path.string());
    }

    const auto shape_pos = header.find("'shape'");
    if (shape_pos == std::string::npos) {
        throw std::runtime_error("Missing shape in .npy header: " + path.string());
    }
    const auto lparen = header.find('(', shape_pos);
    const auto rparen = header.find(')', lparen);
    if (lparen == std::string::npos || rparen == std::string::npos) {
        throw std::runtime_error("Malformed shape tuple in .npy header: " + path.string());
    }

    NpyArrayF32 out;
    std::string dims_str = header.substr(lparen + 1, rparen - lparen - 1);
    std::size_t pos = 0;
    std::size_t total = 1;
    while (pos < dims_str.size()) {
        while (pos < dims_str.size() && (dims_str[pos] == ' ' || dims_str[pos] == ',')) ++pos;
        if (pos >= dims_str.size()) break;
        std::size_t end = pos;
        while (end < dims_str.size() && dims_str[end] >= '0' && dims_str[end] <= '9') ++end;
        if (end > pos) {
            const std::size_t dim = std::stoull(dims_str.substr(pos, end - pos));
            out.shape.push_back(dim);
            total *= dim;
            pos = end;
        } else {
            ++pos;
        }
    }

    out.data.resize(total);
    if (total > 0) {
        ifs.read(reinterpret_cast<char*>(out.data.data()), static_cast<std::streamsize>(total * sizeof(float)));
        if (!ifs) {
            throw std::runtime_error("Truncated .npy data payload: " + path.string());
        }
    }
    return out;
}

}  // namespace chord_gpt::core
