add_executable(int8-linear-check int8_linear_check.cpp)
target_include_directories(int8-linear-check PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(int8-linear-check PRIVATE ${SD_LIB} ggml)
target_compile_features(int8-linear-check PRIVATE cxx_std_17)

add_executable(attention-check attention_check.cpp)
target_include_directories(attention-check PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(attention-check PRIVATE ${SD_LIB} ggml)
target_compile_features(attention-check PRIVATE cxx_std_17)

add_executable(rope-check rope_check.cpp)
target_include_directories(rope-check PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(rope-check PRIVATE ${SD_LIB} ggml)
target_compile_features(rope-check PRIVATE cxx_std_17)
