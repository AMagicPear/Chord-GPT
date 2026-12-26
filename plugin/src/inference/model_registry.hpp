#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace chord_gpt::inference {

enum class TimeUnit {
    NotatedBeat = 0,
    LegacyQuarter = 1,
};

struct ModelSpec {
    std::string id;
    std::string name;
    std::filesystem::path onnx_path;
    TimeUnit time_unit = TimeUnit::NotatedBeat;
    int chord_stride = 2;
    float change_logit_offset = 1.0986122886681098f;  // std::log(3.0) for Structured; 0.0 for v1/v2
    std::string description;
    bool is_custom = false;
};

struct ModelCatalog {
    std::string default_model_id;
    std::vector<ModelSpec> models;
};

namespace detail {

inline bool parse_json_string_field(const std::string& obj, const std::string& key, std::string& out) {
    const std::string needle = "\"" + key + "\"";
    const auto pos = obj.find(needle);
    if (pos == std::string::npos) return false;
    const auto colon = obj.find(':', pos + needle.size());
    if (colon == std::string::npos) return false;
    const auto q1 = obj.find('"', colon + 1);
    if (q1 == std::string::npos) return false;
    std::string val;
    for (std::size_t i = q1 + 1; i < obj.size(); ++i) {
        if (obj[i] == '\\' && i + 1 < obj.size()) {
            val.push_back(obj[++i]);
        } else if (obj[i] == '"') {
            out = std::move(val);
            return true;
        } else {
            val.push_back(obj[i]);
        }
    }
    return false;
}

inline bool parse_json_number_field(const std::string& obj, const std::string& key, double& out) {
    const std::string needle = "\"" + key + "\"";
    const auto pos = obj.find(needle);
    if (pos == std::string::npos) return false;
    const auto colon = obj.find(':', pos + needle.size());
    if (colon == std::string::npos) return false;
    std::size_t p = colon + 1;
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
    char* end_ptr = nullptr;
    out = std::strtod(obj.c_str() + p, &end_ptr);
    return end_ptr != obj.c_str() + p;
}

inline TimeUnit parse_time_unit(const std::string& s) {
    if (s == "legacy_quarter" || s == "quarter") return TimeUnit::LegacyQuarter;
    return TimeUnit::NotatedBeat;
}

}  // namespace detail

inline ModelSpec make_custom_model_spec(const std::filesystem::path& onnx_path) {
    ModelSpec spec;
    const std::string stem = onnx_path.stem().string();
    spec.id = "custom:" + stem;
    spec.name = stem + " (Custom)";
    spec.onnx_path = onnx_path;
    spec.is_custom = true;

    // Check optional sidecar <stem>.json for exact metadata
    auto sidecar = onnx_path;
    sidecar.replace_extension(".json");
    std::error_code ec;
    if (std::filesystem::exists(sidecar, ec)) {
        std::ifstream ifs(sidecar);
        std::stringstream ss;
        ss << ifs.rdbuf();
        const std::string text = ss.str();
        std::string tmp;
        double num = 0.0;
        if (detail::parse_json_string_field(text, "name", tmp)) spec.name = tmp;
        if (detail::parse_json_string_field(text, "description", tmp)) spec.description = tmp;
        if (detail::parse_json_string_field(text, "time_unit", tmp)) spec.time_unit = detail::parse_time_unit(tmp);
        if (detail::parse_json_number_field(text, "chord_stride", num)) spec.chord_stride = std::max(1, static_cast<int>(std::llround(num)));
        if (detail::parse_json_number_field(text, "change_logit_offset", num)) spec.change_logit_offset = static_cast<float>(num);
        return spec;
    }

    // Heuristic fallback from filename when no sidecar metadata is present
    std::string lower = stem;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower.find("v1") != std::string::npos || lower.find("v2") != std::string::npos ||
        lower.find("masked") != std::string::npos || lower.find("conformer") != std::string::npos) {
        spec.time_unit = TimeUnit::LegacyQuarter;
        spec.change_logit_offset = 0.0f;
    } else {
        spec.time_unit = TimeUnit::NotatedBeat;
        spec.change_logit_offset = std::log(3.0f);
    }
    return spec;
}

inline ModelCatalog discover_models(
    const std::filesystem::path& assets_dir,
    const std::filesystem::path& user_models_dir = {}) {

    ModelCatalog cat;
    std::error_code ec;

    const auto manifest_path = assets_dir / "models.json";
    if (std::filesystem::exists(manifest_path, ec)) {
        std::ifstream ifs(manifest_path);
        std::stringstream ss;
        ss << ifs.rdbuf();
        const std::string text = ss.str();

        detail::parse_json_string_field(text, "default_model", cat.default_model_id);

        const auto arr_pos = text.find("\"models\"");
        const auto lbrack = (arr_pos != std::string::npos) ? text.find('[', arr_pos) : std::string::npos;
        const auto rbrack = (lbrack != std::string::npos) ? text.find(']', lbrack) : std::string::npos;
        if (lbrack != std::string::npos && rbrack != std::string::npos) {
            std::size_t pos = lbrack + 1;
            while (pos < rbrack) {
                const auto obj_start = text.find('{', pos);
                if (obj_start == std::string::npos || obj_start >= rbrack) break;
                const auto obj_end = text.find('}', obj_start);
                if (obj_end == std::string::npos || obj_end > rbrack) break;
                const std::string obj = text.substr(obj_start, obj_end - obj_start + 1);
                pos = obj_end + 1;

                ModelSpec spec;
                std::string file;
                if (!detail::parse_json_string_field(obj, "file", file)) continue;
                spec.onnx_path = assets_dir / file;
                if (!std::filesystem::exists(spec.onnx_path, ec)) continue;

                if (!detail::parse_json_string_field(obj, "id", spec.id)) spec.id = spec.onnx_path.stem().string();
                if (!detail::parse_json_string_field(obj, "name", spec.name)) spec.name = spec.id;
                detail::parse_json_string_field(obj, "description", spec.description);

                std::string tu;
                if (detail::parse_json_string_field(obj, "time_unit", tu)) {
                    spec.time_unit = detail::parse_time_unit(tu);
                }
                double num = 0.0;
                if (detail::parse_json_number_field(obj, "chord_stride", num)) {
                    spec.chord_stride = std::max(1, static_cast<int>(std::llround(num)));
                }
                if (detail::parse_json_number_field(obj, "change_logit_offset", num)) {
                    spec.change_logit_offset = static_cast<float>(num);
                }
                cat.models.push_back(std::move(spec));
            }
        }
    }

    // Fallback: if models.json wasn't found or listed nothing, pick up any .onnx in assets_dir
    if (cat.models.empty() && std::filesystem::exists(assets_dir, ec)) {
        const auto default_onnx = assets_dir / "equiharm_structured.onnx";
        if (std::filesystem::exists(default_onnx, ec)) {
            ModelSpec s;
            s.id = "structured";
            s.name = "EquiHarm-Structured (3-Seed)";
            s.onnx_path = default_onnx;
            s.time_unit = TimeUnit::NotatedBeat;
            s.chord_stride = 2;
            s.change_logit_offset = std::log(3.0f);
            cat.models.push_back(std::move(s));
            cat.default_model_id = "structured";
        }
    }

    // Also scan user models directory (e.g. ~/Library/Application Support/Chord-GPT/models)
    if (!user_models_dir.empty() && std::filesystem::exists(user_models_dir, ec)) {
        std::vector<std::filesystem::path> extras;
        for (const auto& entry : std::filesystem::directory_iterator(user_models_dir, ec)) {
            if (entry.is_regular_file() && entry.path().extension() == ".onnx") {
                extras.push_back(entry.path());
            }
        }
        std::sort(extras.begin(), extras.end());
        for (const auto& p : extras) {
            cat.models.push_back(make_custom_model_spec(p));
        }
    }

    if (cat.default_model_id.empty() && !cat.models.empty()) {
        cat.default_model_id = cat.models.front().id;
    }
    return cat;
}

}  // namespace chord_gpt::inference
