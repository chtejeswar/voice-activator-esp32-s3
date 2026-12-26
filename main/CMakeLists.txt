idf_component_register(
    SRCS
        "main.c"
        "microphone.c"
        "audio_preprocessing.c"
        "speech_embedding.c"
        "wake_word.c"
        "command_recognition.c"
        "led_control.c"
        "system_monitor.c"
        "tflm_runner.cc"
        "fast_kernels.cc"
        "stream_embedding.cc"
    INCLUDE_DIRS "."
    REQUIRES esp_driver_gpio esp_driver_i2s esp_psram esp_timer spi_flash esp_system esp_driver_usb_serial_jtag esp_driver_uart
)

# ---- Models are embedded straight from ../models (16-byte aligned for TFLM) ----
set(MODEL_DIR "${CMAKE_CURRENT_LIST_DIR}/../models")

foreach(required embedding_model_int8.tflite hello_esp.tflite)
    if(NOT EXISTS "${MODEL_DIR}/${required}")
        message(FATAL_ERROR "Missing models/${required}. See README.md (tools/convert_embedding.py).")
    endif()
    target_add_binary_data(${COMPONENT_LIB} "${MODEL_DIR}/${required}" BINARY ALIGN 16)
endforeach()

# Stage-2 command model is optional at build time (trained with tools/train_commands.py)
if(EXISTS "${MODEL_DIR}/command_model.tflite")
    target_add_binary_data(${COMPONENT_LIB} "${MODEL_DIR}/command_model.tflite" BINARY ALIGN 16)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE HAVE_COMMAND_MODEL=1)
    message(STATUS "Voice activator: command_model.tflite found - stage 2 enabled")
else()
    message(WARNING "Voice activator: models/command_model.tflite not found - stage 2 disabled")
endif()
