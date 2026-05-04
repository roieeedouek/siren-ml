cmake_minimum_required(VERSION 3.13)

# Pull in pico-sdk via the standard import shim. PICO_SDK_PATH must be set.
include($ENV{PICO_SDK_PATH}/external/pico_sdk_import.cmake)

project(siren_detect C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

pico_sdk_init()

if(NOT DEFINED ENV{TFLM_PATH})
    message(FATAL_ERROR "TFLM_PATH env var must point to a tflite-micro checkout")
endif()
set(TFLM_DIR $ENV{TFLM_PATH})

# tflite-micro ships a CMake helper; we depend on the prebuilt static lib it
# produces under tensorflow/lite/micro/tools/make/gen/<target>/lib.
add_library(tflite_micro STATIC IMPORTED)
set_target_properties(tflite_micro PROPERTIES
    IMPORTED_LOCATION
        ${TFLM_DIR}/gen/cortex_m_generic_cortex-m0plus_default/lib/libtensorflow-microlite.a
    INTERFACE_INCLUDE_DIRECTORIES
        "${TFLM_DIR};${TFLM_DIR}/third_party/flatbuffers/include;${TFLM_DIR}/third_party/gemmlowp;${TFLM_DIR}/third_party/ruy"
)

add_executable(siren_detect
    main.cpp
    audio_capture.cpp
    mfcc.cpp
)

target_include_directories(siren_detect PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(siren_detect
    pico_stdlib
    hardware_pio
    hardware_dma
    hardware_irq
    tflite_micro
)

pico_enable_stdio_usb(siren_detect 1)
pico_enable_stdio_uart(siren_detect 0)
pico_add_extra_outputs(siren_detect)
