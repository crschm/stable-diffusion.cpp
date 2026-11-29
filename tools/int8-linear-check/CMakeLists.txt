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

add_executable(vae-decode-check vae_decode_check.cpp)
target_include_directories(vae-decode-check PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(vae-decode-check PRIVATE ${SD_LIB} ggml)
target_compile_features(vae-decode-check PRIVATE cxx_std_17)

add_executable(conv2d-check conv2d_check.cpp)
target_include_directories(conv2d-check PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(conv2d-check PRIVATE ${SD_LIB} ggml)
target_compile_features(conv2d-check PRIVATE cxx_std_17)

add_executable(fuse-check fuse_check.cpp)
target_include_directories(fuse-check PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(fuse-check PRIVATE ${SD_LIB} ggml)
target_compile_features(fuse-check PRIVATE cxx_std_17)
