add_executable(strength-sigma-check strength_sigma_check.cpp)
target_include_directories(strength-sigma-check PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(strength-sigma-check PRIVATE ${SD_LIB} ggml)
target_compile_features(strength-sigma-check PRIVATE cxx_std_17)
