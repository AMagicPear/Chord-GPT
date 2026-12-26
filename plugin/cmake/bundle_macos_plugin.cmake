# Post-build macOS bundle packager for AU (.component), VST3 (.vst3), and Standalone (.app).
# Embeds model assets + libonnxruntime.dylib, rewrites rpath/install_name to
# @loader_path/../Frameworks/, ad-hoc codesigns (required on Apple Silicon),
# and optionally installs into ~/Library/Audio/Plug-Ins/.

if(NOT DEFINED BUNDLE_DIR OR NOT DEFINED BINARY_PATH OR NOT DEFINED ASSETS_DIR OR NOT DEFINED ORT_LIB)
    message(FATAL_ERROR "Missing required arguments to bundle_macos_plugin.cmake")
endif()

message(STATUS "[Bundle] Packaging ${BUNDLE_DIR}")

set(RESOURCES_ASSETS_DIR "${BUNDLE_DIR}/Contents/Resources/assets")
set(FRAMEWORKS_DIR "${BUNDLE_DIR}/Contents/Frameworks")
file(MAKE_DIRECTORY "${RESOURCES_ASSETS_DIR}")
file(MAKE_DIRECTORY "${FRAMEWORKS_DIR}")

# 1. Copy runtime models (*.onnx), model registry (models.json), & prior assets into Contents/Resources/assets/
foreach(asset IN ITEMS models.json decoder.json transition_prior.npy key_prior.npy)
    if(EXISTS "${ASSETS_DIR}/${asset}")
        configure_file("${ASSETS_DIR}/${asset}" "${RESOURCES_ASSETS_DIR}/${asset}" COPYONLY)
    else()
        message(WARNING "Missing plugin asset: ${ASSETS_DIR}/${asset}")
    endif()
endforeach()
file(GLOB ONNX_MODELS "${ASSETS_DIR}/*.onnx")
foreach(onnx_file IN LISTS ONNX_MODELS)
    get_filename_component(onnx_name "${onnx_file}" NAME)
    configure_file("${onnx_file}" "${RESOURCES_ASSETS_DIR}/${onnx_name}" COPYONLY)
endforeach()

# 2. Discover exact linked onnxruntime dependency path via otool -L
execute_process(
    COMMAND otool -L "${BINARY_PATH}"
    OUTPUT_VARIABLE OTOOL_OUT
    RESULT_VARIABLE OTOOL_RES
)
if(NOT OTOOL_RES EQUAL 0)
    message(FATAL_ERROR "otool -L failed on ${BINARY_PATH}")
endif()

string(REGEX MATCH "[^\n\r\t ]*libonnxruntime[^\n\r\t ]*\\.dylib" LINKED_ORT_PATH "${OTOOL_OUT}")
get_filename_component(ORT_REAL_PATH "${ORT_LIB}" REALPATH)

if(LINKED_ORT_PATH)
    get_filename_component(ORT_LINK_NAME "${LINKED_ORT_PATH}" NAME)
else()
    get_filename_component(ORT_LINK_NAME "${ORT_REAL_PATH}" NAME)
endif()

set(BUNDLED_ORT_PATH "${FRAMEWORKS_DIR}/${ORT_LINK_NAME}")
file(COPY_FILE "${ORT_REAL_PATH}" "${BUNDLED_ORT_PATH}")
file(CHMOD "${BUNDLED_ORT_PATH}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)

# 3. Rewrite install_name of bundled dylib & binary reference to @loader_path/../Frameworks/
execute_process(
    COMMAND install_name_tool -id "@loader_path/../Frameworks/${ORT_LINK_NAME}" "${BUNDLED_ORT_PATH}"
    RESULT_VARIABLE ID_RES
)
if(NOT ID_RES EQUAL 0)
    message(FATAL_ERROR "install_name_tool -id failed on ${BUNDLED_ORT_PATH}")
endif()

if(LINKED_ORT_PATH AND NOT LINKED_ORT_PATH STREQUAL "@loader_path/../Frameworks/${ORT_LINK_NAME}")
    execute_process(
        COMMAND install_name_tool -change "${LINKED_ORT_PATH}" "@loader_path/../Frameworks/${ORT_LINK_NAME}" "${BINARY_PATH}"
        RESULT_VARIABLE CHG_RES
    )
    if(NOT CHG_RES EQUAL 0)
        message(FATAL_ERROR "install_name_tool -change failed on ${BINARY_PATH}")
    endif()
endif()

# Also fix any Homebrew @rpath/libonnxruntime dependencies inside bundled dylib if needed
execute_process(
    COMMAND codesign --force --deep --sign - "${BUNDLED_ORT_PATH}"
    RESULT_VARIABLE SIGN_ORT_RES
)
execute_process(
    COMMAND codesign --force --deep --sign - "${BUNDLE_DIR}"
    RESULT_VARIABLE SIGN_BUNDLE_RES
)
if(NOT SIGN_BUNDLE_RES EQUAL 0)
    message(FATAL_ERROR "Ad-hoc codesign failed on ${BUNDLE_DIR}")
endif()

# 4. Optionally copy bundled + signed AU/VST3 to user plugin directory
if(DEFINED INSTALL_DIR AND NOT INSTALL_DIR STREQUAL "")
    get_filename_component(BUNDLE_NAME "${BUNDLE_DIR}" NAME)
    file(MAKE_DIRECTORY "${INSTALL_DIR}")
    set(DEST_BUNDLE "${INSTALL_DIR}/${BUNDLE_NAME}")
    if(EXISTS "${DEST_BUNDLE}")
        file(REMOVE_RECURSE "${DEST_BUNDLE}")
    endif()
    execute_process(
        COMMAND ditto "${BUNDLE_DIR}" "${DEST_BUNDLE}"
        RESULT_VARIABLE COPY_RES
    )
    if(NOT COPY_RES EQUAL 0)
        message(FATAL_ERROR "Failed to install ${BUNDLE_NAME} to ${INSTALL_DIR}")
    endif()
    message(STATUS "[Bundle] Installed ${DEST_BUNDLE}")
endif()
