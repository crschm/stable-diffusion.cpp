add_executable(sample-journal-check sample_journal_check.cpp)
target_include_directories(sample-journal-check PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(sample-journal-check PRIVATE ${SD_LIB} ggml)
target_compile_features(sample-journal-check PRIVATE cxx_std_17)
