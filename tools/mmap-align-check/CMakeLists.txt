add_executable(mmap-align-check mmap_align_check.cpp)
target_include_directories(mmap-align-check PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(mmap-align-check PRIVATE ${SD_LIB} ggml)
target_compile_features(mmap-align-check PRIVATE cxx_std_17)
