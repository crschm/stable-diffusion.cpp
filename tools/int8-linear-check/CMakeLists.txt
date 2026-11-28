add_executable(int8-linear-check int8_linear_check.cpp)
target_include_directories(int8-linear-check PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(int8-linear-check PRIVATE ${SD_LIB} ggml)
target_compile_features(int8-linear-check PRIVATE cxx_std_17)
