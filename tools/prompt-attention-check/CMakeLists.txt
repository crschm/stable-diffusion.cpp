add_executable(prompt-attention-check prompt_attention_check.cpp)
target_include_directories(prompt-attention-check PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(prompt-attention-check PRIVATE ${SD_LIB} ggml)
target_compile_features(prompt-attention-check PRIVATE cxx_std_17)
