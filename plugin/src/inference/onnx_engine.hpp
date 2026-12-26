#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef ORT_API_MANUAL_INIT
#define ORT_API_MANUAL_INIT
#endif
#include <onnxruntime_cxx_api.h>

#include "core/melody_grid.hpp"
#include "core/viterbi_decoder.hpp"
#include "inference/model_registry.hpp"

namespace chord_gpt::inference {

// Abstract interface so Structured, single-seed fast, v2 Conformer, or future Adaptive models can be hot-swapped.
class InferenceModel {
public:
    virtual ~InferenceModel() = default;
    virtual bool is_loaded() const = 0;
    virtual std::string name() const = 0;
    virtual int chord_stride() const = 0;
    virtual float change_logit_offset() const = 0;
    virtual TimeUnit time_unit() const = 0;
    virtual core::CachedNeuralEmissions run(const core::MelodyGrid& grid) = 0;
};

struct OnnxStructuredOptions {
    int intra_op_threads = 0;   // 0 = ONNX Runtime default
    int inter_op_threads = 0;   // 0 = ONNX Runtime default
    int chord_stride = 2;
    float change_logit_offset = 1.0986122886681098f;  // std::log(3.0)
    TimeUnit time_unit = TimeUnit::NotatedBeat;
    bool enable_coreml = false;  // CPU is exact & deterministic; CoreML optional on Apple Silicon
};

class OnnxStructuredEngine final : public InferenceModel {
public:
    using Options = OnnxStructuredOptions;

    OnnxStructuredEngine()
        : ort_init_(), env_(ORT_LOGGING_LEVEL_WARNING, "ChordGPT") {}

    explicit OnnxStructuredEngine(const std::filesystem::path& model_path, const Options& opts = Options{})
        : ort_init_(), env_(ORT_LOGGING_LEVEL_WARNING, "ChordGPT") {
        load(model_path, opts);
    }

    explicit OnnxStructuredEngine(const ModelSpec& spec, bool enable_coreml = false)
        : ort_init_(), env_(ORT_LOGGING_LEVEL_WARNING, "ChordGPT") {
        load_spec(spec, enable_coreml);
    }

    void load_spec(const ModelSpec& spec, bool enable_coreml = false) {
        Options opts;
        opts.chord_stride = spec.chord_stride;
        opts.change_logit_offset = spec.change_logit_offset;
        opts.time_unit = spec.time_unit;
        opts.enable_coreml = enable_coreml;
        load(spec.onnx_path, opts);
        model_name_ = spec.name;
    }

    void load(const std::filesystem::path& model_path, const Options& opts = Options{}) {
        if (!std::filesystem::exists(model_path)) {
            throw std::runtime_error("ONNX model file not found: " + model_path.string());
        }
        opts_ = opts;
        model_name_ = model_path.stem().string();

        Ort::SessionOptions session_opts;
        if (opts.intra_op_threads > 0) {
            session_opts.SetIntraOpNumThreads(opts.intra_op_threads);
        }
        if (opts.inter_op_threads > 0) {
            session_opts.SetInterOpNumThreads(opts.inter_op_threads);
        }
        session_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#if defined(__APPLE__) && defined(CHORD_GPT_HAS_COREML_EP)
        if (opts.enable_coreml) {
            try {
                std::unordered_map<std::string, std::string> ep_opts;
                ep_opts["ModelFormat"] = "MLProgram";
                session_opts.AppendExecutionProvider("CoreML", ep_opts);
            } catch (...) {
                // Keep CPU provider
            }
        }
#endif

        session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_opts);
    }

    bool is_loaded() const override { return session_ != nullptr; }
    std::string name() const override { return model_name_; }
    int chord_stride() const override { return opts_.chord_stride; }
    float change_logit_offset() const override { return opts_.change_logit_offset; }
    TimeUnit time_unit() const override { return opts_.time_unit; }

    core::CachedNeuralEmissions run(const core::MelodyGrid& raw_grid) override {
        if (!session_) {
            throw std::runtime_error("ONNX session is not loaded");
        }

        const core::MelodyGrid grid = core::align_grid_to_stride(raw_grid, opts_.chord_stride);
        const int64_t Tm = static_cast<int64_t>(grid.T);
        if (Tm < opts_.chord_stride) {
            throw std::invalid_argument("Melody grid is too short for inference");
        }

        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        const std::array<int64_t, 2> shape_1d = {1, Tm};
        const std::array<int64_t, 3> shape_scalar = {1, Tm, core::NUM_SCALAR_FEATS};

        std::vector<Ort::Value> inputs;
        inputs.reserve(5);
        inputs.push_back(Ort::Value::CreateTensor<int64_t>(
            mem_info, const_cast<int64_t*>(grid.mel_pc.data()), grid.mel_pc.size(),
            shape_1d.data(), shape_1d.size()));
        inputs.push_back(Ort::Value::CreateTensor<int64_t>(
            mem_info, const_cast<int64_t*>(grid.mel_prev_iv.data()), grid.mel_prev_iv.size(),
            shape_1d.data(), shape_1d.size()));
        inputs.push_back(Ort::Value::CreateTensor<int64_t>(
            mem_info, const_cast<int64_t*>(grid.mel_next_iv.data()), grid.mel_next_iv.size(),
            shape_1d.data(), shape_1d.size()));
        inputs.push_back(Ort::Value::CreateTensor<float>(
            mem_info, const_cast<float*>(grid.scalar_feats.data()), grid.scalar_feats.size(),
            shape_scalar.data(), shape_scalar.size()));
        inputs.push_back(Ort::Value::CreateTensor<int64_t>(
            mem_info, const_cast<int64_t*>(grid.meter_ids.data()), grid.meter_ids.size(),
            shape_1d.data(), shape_1d.size()));

        static constexpr const char* kInputNames[5] = {
            "mel_pc", "mel_prev_iv", "mel_next_iv", "scalar_feats", "meter_ids"
        };
        static constexpr const char* kOutputNames[3] = {
            "chord_313_logits", "change_logits", "key_logits"
        };

        auto outputs = session_->Run(
            Ort::RunOptions{nullptr},
            kInputNames, inputs.data(), 5,
            kOutputNames, 3);

        if (outputs.size() != 3) {
            throw std::runtime_error("Unexpected ONNX output count");
        }

        const auto chord_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        if (chord_shape.size() != 3 || chord_shape[0] != 1 || chord_shape[2] != core::TOTAL_CHORD_VOCAB) {
            throw std::runtime_error("Unexpected chord_313_logits shape");
        }
        const int Tc = static_cast<int>(chord_shape[1]);

        core::CachedNeuralEmissions out;
        out.chord_steps = Tc;
        out.chord_stride = opts_.chord_stride;
        out.change_logit_offset = opts_.change_logit_offset;
        out.mel_pc = grid.mel_pc;

        const float* p_chord = outputs[0].GetTensorData<float>();
        const float* p_change = outputs[1].GetTensorData<float>();
        const float* p_key = outputs[2].GetTensorData<float>();

        out.chord_313_logits.assign(p_chord, p_chord + static_cast<std::size_t>(Tc) * core::TOTAL_CHORD_VOCAB);
        out.change_logits.assign(p_change, p_change + static_cast<std::size_t>(Tc));
        out.key_logits.assign(p_key, p_key + static_cast<std::size_t>(Tc) * core::NUM_KEYS);
        return out;
    }

private:
    struct OrtApiInitializer {
        OrtApiInitializer() {
            static std::once_flag once;
            std::call_once(once, []() {
                constexpr uint32_t kApiVersion =
#if defined(_WIN32)
                    17;  // Compatible with both bundled ORT 1.20+ and Windows 11 System32 ORT 1.17
#else
                    ORT_API_VERSION;
#endif
                const OrtApi* api = OrtGetApiBase()->GetApi(kApiVersion);
                if (!api) {
                    throw std::runtime_error("Failed to initialize ONNX Runtime C API");
                }
                Ort::InitApi(api);
            });
        }
    };

    OrtApiInitializer ort_init_;
    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    Options opts_;
    std::string model_name_ = "EquiHarm-Structured";
};

}  // namespace chord_gpt::inference
