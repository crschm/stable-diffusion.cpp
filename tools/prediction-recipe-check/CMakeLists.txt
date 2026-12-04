add_executable(prediction-recipe-check prediction_recipe_check.cpp "${PROJECT_SOURCE_DIR}/examples/server/recipe_context.cpp")
target_include_directories(prediction-recipe-check PRIVATE "${PROJECT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/examples" "${PROJECT_SOURCE_DIR}/examples/server" "${PROJECT_SOURCE_DIR}/thirdparty")
target_link_libraries(prediction-recipe-check PRIVATE ${SD_LIB} ggml)
target_compile_features(prediction-recipe-check PRIVATE cxx_std_17)
