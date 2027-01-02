cmake_minimum_required (VERSION 3.10)

project("pebbleAgent")

# Add all headers and code files
file(GLOB_RECURSE FILES_SRC "src/*.cpp" "src/*.h")

add_library(pebbleAgent OBJECT ${FILES_SRC})

# Set C++ version to 20
set_target_properties(pebbleAgent PROPERTIES LINKER_LANGUAGE CXX)
set_target_properties(pebbleAgent PROPERTIES CXX_STANDARD 20)

target_link_libraries(pebbleAgent PUBLIC RocketForgeInference)

target_compile_definitions(pebbleAgent PRIVATE PEBBLE_AGENT_MODELS_PATH="${CMAKE_CURRENT_SOURCE_DIR}/Models")