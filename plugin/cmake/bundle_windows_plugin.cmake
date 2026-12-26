# Post-build Windows packager for VST3 (.vst3 bundle) and Standalone (.exe).
# Copies onnxruntime.dll right next to the binary and embeds model/prior assets
# into Contents/Resources/assets/ (VST3) or assets/ next to the .exe (Standalone).

if(NOT DEFINED BINARY_PATH OR NOT DEFINED ASSETS_DIR OR NOT DEFINED ORT_DLL)
    message(FATAL_ERROR "Missing required arguments to bundle_windows_plugin.cmake")
endif()

get_filename_component(BINARY_DIR "${BINARY_PATH}" DIRECTORY)
file(MAKE_DIRECTORY "${BINARY_DIR}")
message(STATUS "[Bundle-Win] Packaging ${BINARY_PATH}")

# 1. Copy onnxruntime.dll (and optional providers shared dll) next to the binary
if(EXISTS "${ORT_DLL}")
    file(COPY_FILE "${ORT_DLL}" "${BINARY_DIR}/onnxruntime.dll")
    get_filename_component(ORT_DLL_DIR "${ORT_DLL}" DIRECTORY)
    if(EXISTS "${ORT_DLL_DIR}/onnxruntime_providers_shared.dll")
        file(COPY_FILE "${ORT_DLL_DIR}/onnxruntime_providers_shared.dll"
                       "${BINARY_DIR}/onnxruntime_providers_shared.dll")
    endif()
else()
    message(FATAL_ERROR "ONNX Runtime DLL not found: ${ORT_DLL}")
endif()

# 2. Copy models, registry, and prior assets
if(IS_VST3_BUNDLE)
    # VST3 layout: Chord-GPT.vst3/Contents/x86_64-win/Chord-GPT.vst3
    # -> Chord-GPT.vst3/Contents/Resources/assets/
    get_filename_component(CONTENTS_DIR "${BINARY_DIR}" DIRECTORY)
    set(DEST_ASSETS_DIR "${CONTENTS_DIR}/Resources/assets")
else()
    # Standalone layout: <dir>/Chord-GPT.exe -> <dir>/assets/
    set(DEST_ASSETS_DIR "${BINARY_DIR}/assets")
endif()

file(MAKE_DIRECTORY "${DEST_ASSETS_DIR}")

foreach(asset IN ITEMS models.json decoder.json transition_prior.npy key_prior.npy)
    if(EXISTS "${ASSETS_DIR}/${asset}")
        configure_file("${ASSETS_DIR}/${asset}" "${DEST_ASSETS_DIR}/${asset}" COPYONLY)
    else()
        message(WARNING "Missing plugin asset: ${ASSETS_DIR}/${asset}")
    endif()
endforeach()

file(GLOB ONNX_MODELS "${ASSETS_DIR}/*.onnx")
foreach(onnx_file IN LISTS ONNX_MODELS)
    get_filename_component(onnx_name "${onnx_file}" NAME)
    configure_file("${onnx_file}" "${DEST_ASSETS_DIR}/${onnx_name}" COPYONLY)
endforeach()

message(STATUS "[Bundle-Win] Copied runtime DLL & assets to ${DEST_ASSETS_DIR}")
