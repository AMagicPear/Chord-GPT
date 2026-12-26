cmake_minimum_required(VERSION 3.24)
project(ChordGPTPlugin VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(CHORD_GPT_BUILD_JUCE "Build the JUCE plugin targets (AU, VST3, Standalone)" OFF)
option(CHORD_GPT_BUILD_TESTS "Build the portable C++ tests" ON)
option(CHORD_GPT_ENABLE_ONNX "Enable ONNX Runtime inference targets" ON)
option(CHORD_GPT_COPY_PLUGIN_AFTER_BUILD "Install AU/VST3 into ~/Library/Audio/Plug-Ins after bundling" ON)

get_filename_component(CHORD_GPT_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(CHORD_GPT_ASSETS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/assets")

# Pure C++20 portable core (zero JUCE / zero ONNX dependency)
add_library(chord_gpt_core INTERFACE)
target_include_directories(chord_gpt_core INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/src")

# Locate ONNX Runtime
set(CHORD_GPT_ORT_FOUND OFF)
set(CHORD_GPT_ORT_DLL "")
if(CHORD_GPT_ENABLE_ONNX)
    set(_ort_hints
        "${ONNXRUNTIME_ROOT}"
        "$ENV{ONNXRUNTIME_ROOT}"
        "/opt/homebrew/opt/onnxruntime"
        "/usr/local/opt/onnxruntime"
    )
    list(APPEND CMAKE_PREFIX_PATH ${_ort_hints})
    find_package(onnxruntime CONFIG QUIET)
    if(TARGET onnxruntime::onnxruntime)
        set(CHORD_GPT_ORT_FOUND ON)
        get_target_property(CHORD_GPT_ORT_LIB onnxruntime::onnxruntime IMPORTED_LOCATION_RELEASE)
        if(NOT CHORD_GPT_ORT_LIB)
            get_target_property(CHORD_GPT_ORT_LIB onnxruntime::onnxruntime IMPORTED_LOCATION)
        endif()
        message(STATUS "Found ONNX Runtime via CMake config: ${CHORD_GPT_ORT_LIB}")
    else()
        find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
            HINTS ${_ort_hints}
            PATH_SUFFIXES include include/onnxruntime include/onnxruntime/core/session)
        find_library(ONNXRUNTIME_LIB onnxruntime
            HINTS ${_ort_hints}
            PATH_SUFFIXES lib)
        if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIB)
            add_library(onnxruntime::onnxruntime SHARED IMPORTED)
            if(WIN32)
                find_file(ONNXRUNTIME_DLL onnxruntime.dll
                    HINTS ${_ort_hints}
                    PATH_SUFFIXES lib bin)
                set(CHORD_GPT_ORT_DLL "${ONNXRUNTIME_DLL}")
                set_target_properties(onnxruntime::onnxruntime PROPERTIES
                    IMPORTED_IMPLIB "${ONNXRUNTIME_LIB}"
                    IMPORTED_LOCATION "${ONNXRUNTIME_DLL}"
                    INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}"
                )
            else()
                set_target_properties(onnxruntime::onnxruntime PROPERTIES
                    IMPORTED_LOCATION "${ONNXRUNTIME_LIB}"
                    INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}"
                )
            endif()
            set(CHORD_GPT_ORT_FOUND ON)
            set(CHORD_GPT_ORT_LIB "${ONNXRUNTIME_LIB}")
            message(STATUS "Found ONNX Runtime manually: ${ONNXRUNTIME_LIB} (DLL: ${CHORD_GPT_ORT_DLL})")
        endif()
    endif()
endif()

if(CHORD_GPT_ORT_FOUND)
    add_library(chord_gpt_inference INTERFACE)
    target_link_libraries(chord_gpt_inference INTERFACE chord_gpt_core onnxruntime::onnxruntime)
endif()

if(CHORD_GPT_BUILD_TESTS)
    enable_testing()
    add_executable(chord_gpt_core_smoke tests/core_smoke.cpp)
    target_link_libraries(chord_gpt_core_smoke PRIVATE chord_gpt_core)
    add_test(NAME chord_gpt_core_smoke COMMAND chord_gpt_core_smoke)

    if(CHORD_GPT_ORT_FOUND)
        add_executable(chord_gpt_parity_test tests/parity_test.cpp)
        target_link_libraries(chord_gpt_parity_test PRIVATE chord_gpt_inference)
        target_compile_definitions(chord_gpt_parity_test PRIVATE
            CHORD_GPT_REPO_ROOT="${CHORD_GPT_REPO_ROOT}"
        )
        add_test(NAME chord_gpt_parity_test COMMAND chord_gpt_parity_test "${CHORD_GPT_REPO_ROOT}")

        add_executable(chord_gpt_state_exchange_test tests/state_exchange_test.cpp)
        target_link_libraries(chord_gpt_state_exchange_test PRIVATE chord_gpt_inference)
        target_compile_definitions(chord_gpt_state_exchange_test PRIVATE
            CHORD_GPT_REPO_ROOT="${CHORD_GPT_REPO_ROOT}"
        )
        add_test(NAME chord_gpt_state_exchange_test COMMAND chord_gpt_state_exchange_test "${CHORD_GPT_REPO_ROOT}")
    endif()
endif()

if(CHORD_GPT_BUILD_JUCE)
    if(NOT CHORD_GPT_ORT_FOUND)
        message(FATAL_ERROR "ONNX Runtime is required when CHORD_GPT_BUILD_JUCE=ON")
    endif()

    include(FetchContent)
    FetchContent_Declare(
        JUCE
        GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
        GIT_TAG 8.0.4
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(JUCE)

    set(CHORD_GPT_PLUGIN_FORMATS VST3 Standalone)
    if(APPLE)
        list(PREPEND CHORD_GPT_PLUGIN_FORMATS AU)
    endif()

    juce_add_plugin(ChordGPT
        PRODUCT_NAME "Chord-GPT"
        COMPANY_NAME "ChordGPT"
        BUNDLE_ID "com.chordgpt.equiharm"
        IS_SYNTH TRUE
        NEEDS_MIDI_INPUT TRUE
        NEEDS_MIDI_OUTPUT TRUE
        IS_MIDI_EFFECT FALSE
        EDITOR_WANTS_KEYBOARD_FOCUS FALSE
        COPY_PLUGIN_AFTER_BUILD FALSE
        PLUGIN_MANUFACTURER_CODE ChGp
        PLUGIN_CODE EqHm
        FORMATS ${CHORD_GPT_PLUGIN_FORMATS}
        AU_MAIN_TYPE kAudioUnitType_MusicDevice
        VST3_CATEGORIES Instrument Synth
    )

    target_sources(ChordGPT PRIVATE
        src/audio/plugin_processor.cpp
        src/ui/plugin_editor.cpp
        src/ui/timeline_canvas.cpp
    )

    target_include_directories(ChordGPT PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )

    target_compile_definitions(ChordGPT PUBLIC
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0
        CHORD_GPT_DEFAULT_ASSETS_DIR="${CHORD_GPT_ASSETS_DIR}"
    )

    target_link_libraries(ChordGPT PRIVATE
        chord_gpt_inference
        juce::juce_audio_utils
        juce::juce_audio_processors
        juce::juce_gui_extra
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
    )

    if(APPLE)
        function(chord_gpt_bundle_macos target_name install_subdir)
            if(TARGET ${target_name})
                set(_install_dir "")
                if(CHORD_GPT_COPY_PLUGIN_AFTER_BUILD AND NOT install_subdir STREQUAL "")
                    set(_install_dir "$ENV{HOME}/Library/Audio/Plug-Ins/${install_subdir}")
                endif()
                add_custom_command(TARGET ${target_name} POST_BUILD
                    COMMAND "${CMAKE_COMMAND}"
                        "-DBUNDLE_DIR=$<TARGET_BUNDLE_DIR:${target_name}>"
                        "-DBINARY_PATH=$<TARGET_FILE:${target_name}>"
                        "-DASSETS_DIR=${CHORD_GPT_ASSETS_DIR}"
                        "-DORT_LIB=${CHORD_GPT_ORT_LIB}"
                        "-DINSTALL_DIR=${_install_dir}"
                        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bundle_macos_plugin.cmake"
                    COMMENT "Bundling assets, libonnxruntime.dylib, rpath, and codesign for ${target_name}"
                )
            endif()
        endfunction()

        chord_gpt_bundle_macos(ChordGPT_AU "Components")
        chord_gpt_bundle_macos(ChordGPT_VST3 "VST3")
        chord_gpt_bundle_macos(ChordGPT_Standalone "")
    elseif(WIN32)
        if(MSVC)
            target_compile_options(ChordGPT PRIVATE /utf-8)
        endif()

        function(chord_gpt_bundle_windows target_name is_vst3_bundle)
            if(TARGET ${target_name})
                if(MSVC)
                    target_link_libraries(${target_name} PRIVATE delayimp)
                    target_link_options(${target_name} PRIVATE /DELAYLOAD:onnxruntime.dll)
                endif()
                # Run PRE_LINK so onnxruntime.dll & assets are already in place before
                # JUCE's POST_BUILD juce_vst3_helper loads the VST3 to generate moduleinfo.json.
                add_custom_command(TARGET ${target_name} PRE_LINK
                    COMMAND "${CMAKE_COMMAND}"
                        "-DBINARY_PATH=$<TARGET_FILE:${target_name}>"
                        "-DASSETS_DIR=${CHORD_GPT_ASSETS_DIR}"
                        "-DORT_DLL=${CHORD_GPT_ORT_DLL}"
                        "-DIS_VST3_BUNDLE=${is_vst3_bundle}"
                        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bundle_windows_plugin.cmake"
                    COMMENT "Bundling assets and onnxruntime.dll for ${target_name}"
                )
            endif()
        endfunction()

        chord_gpt_bundle_windows(ChordGPT_VST3 TRUE)
        chord_gpt_bundle_windows(ChordGPT_Standalone FALSE)
    endif()
endif()
