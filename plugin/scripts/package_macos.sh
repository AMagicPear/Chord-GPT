#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD_DIR="${1:-${ROOT_DIR}/plugin/build-release}"
ARCHS="${CMAKE_OSX_ARCHITECTURES:-$(uname -m)}"

echo "==> Configuring Chord-GPT Plugin (ARCH=${ARCHS}) in ${BUILD_DIR}"
cmake -S "${ROOT_DIR}/plugin" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_ARCHITECTURES="${ARCHS}" \
    -DCHORD_GPT_BUILD_JUCE=ON \
    -DCHORD_GPT_BUILD_TESTS=ON \
    -DCHORD_GPT_COPY_PLUGIN_AFTER_BUILD=ON

echo "==> Building tests + AU + VST3 + Standalone"
cmake --build "${BUILD_DIR}" --parallel

echo "==> Running CTest parity & audio-engine tests"
ctest --test-dir "${BUILD_DIR}" --output-on-failure

if command -v auval >/dev/null 2>&1; then
    echo "==> Running Apple Audio Unit validation (auval -v aumu EqHm ChGp)"
    auval -v aumu EqHm ChGp
fi

echo "==> Build & validation complete!"
echo "    AU:         ${BUILD_DIR}/ChordGPT_artefacts/Release/AU/Chord-GPT.component"
echo "    VST3:       ${BUILD_DIR}/ChordGPT_artefacts/Release/VST3/Chord-GPT.vst3"
echo "    Standalone: ${BUILD_DIR}/ChordGPT_artefacts/Release/Standalone/Chord-GPT.app"
