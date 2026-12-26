# Chord-GPT Audio Plugin (C++20 + JUCE 8 + ONNX Runtime)

Virtual Instrument plugin (**AU / VST3 / Standalone**) powered by **EquiHarm-Structured**
with single-pass ONNX neural emissions, microsecond C++ Viterbi decoding (with hard chord
locking), `MeterClock` (4/4, 3/4, 6/8, etc.), and DP minimum-voice-leading rendering.

## Architecture

- [`src/core/`](src/core/) — Pure C++20 algorithm kernel (**zero JUCE / zero ONNX dependencies**):
  - `chord_vocab.hpp`: 26 canonical chord qualities (313-class vocab), chroma templates, symbol formatting.
  - `meter_clock.hpp`: Exact invertible quarter-beat ↔ notated-beat clock (`harmonizer/timebase.py`).
  - `melody_grid.hpp`: Skyline reduction & 16th-note melody + metric feature encoding (`harmonizer/data.py`).
  - `viterbi_decoder.hpp`: Global Viterbi decoding with `locked_mask` hard constraints (`harmonizer/structured_decode.py`).
  - `voice_leading.hpp`: Exact DP bass + upper-structure minimum-voice-leading (`harmonizer/voicing.py`).
  - `midi_io.hpp` & `npy_loader.hpp`: Self-contained Standard MIDI File reader/writer and `.npy` prior loader.
- [`src/inference/`](src/inference/) — Background ONNX Runtime layer:
  - `model_registry.hpp`: Discovers bundled models from `assets/models.json`, scans `~/Library/Application Support/Chord-GPT/models/*.onnx`, and supports loading any custom `.onnx` file.
  - `onnx_engine.hpp`: `InferenceModel` interface + `OnnxStructuredEngine`.
  - `inference_worker.hpp`: Dedicated worker thread with request coalescing & async model hot-swapping across `notated_beat` (Structured 3-seed / 1-seed Fast) and `legacy_quarter` (v2 Conformer / v1 Light) models; caches neural emissions so chord locks & slider tweaks re-run Viterbi + DP voicing in **< 1 ms** without re-running the neural network.
- [`src/audio/`](src/audio/) — Real-time audio & MIDI layer (zero allocation / zero deallocation on audio thread):
  - `state_exchange.hpp`: Wait-free `TripleBuffer<AudioTimelineSlot>` + SPSC ring buffer for MIDI capture.
  - `preview_synth.hpp`: Lightweight 16-voice electric piano preview synthesizer.
  - `plugin_processor.hpp/.cpp`: JUCE `AudioProcessor`, host `AudioPlayHead` sync, MIDI Capture, MIDI Out, APVTS + song/lock XML state persistence.
- [`src/ui/`](src/ui/) — Native JUCE 8 Components (EquiHarm Pop-Vector theme):
  - `equiharm_theme.hpp`: Warm cream / electric indigo / marigold / coral palette and custom `EquiHarmLookAndFeel`.
  - `c12_vinyl_widget.hpp`: Beat-synced animated C12 pitch-class vinyl wheel & headphone-cat mascot.
  - `timeline_canvas.hpp/.cpp`: Zoomable bar ruler, read-only melody piano roll, drag-in `.mid`, interactive lockable chord lane.
  - `midi_drag_button.hpp`: External drag-and-drop `.mid` export directly onto DAW tracks (`performExternalDragDropOfFiles`).
  - `plugin_editor.hpp/.cpp`: Toolbar, parameter strip, and status bar with DAW spacebar passthrough.

## Build & Verify

### 1. Core + ONNX Parity Tests (No JUCE required)

```bash
.venv/bin/python scripts/export_parity_fixtures.py
cmake -S plugin -B plugin/build-core -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build plugin/build-core
ctest --test-dir plugin/build-core --output-on-failure -V
```

### 2. Full JUCE 8 Plugin (AU + VST3 + Standalone + macOS Bundling)

```bash
./plugin/scripts/package_macos.sh
```

This builds `Chord-GPT.component` (AU), `Chord-GPT.vst3` (VST3), and `Chord-GPT.app` (Standalone),
embeds `libonnxruntime.1.dylib` into `Contents/Frameworks/` with `@loader_path/../Frameworks/`
rpath rewrite + ad-hoc codesign, embeds model/prior assets into `Contents/Resources/assets/`,
installs AU/VST3 into `~/Library/Audio/Plug-Ins/`, and runs `CTest` + `auval -v aumu EqHm ChGp`.
