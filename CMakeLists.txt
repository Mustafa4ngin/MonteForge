cmake_minimum_required(VERSION 3.14)
project(MonteForge VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Strong optimization flags for numerical / MC workloads
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -ffast-math -DNDEBUG")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Use globs so we can rapidly add real implementation files during waves without editing this file constantly
file(GLOB_RECURSE MONTEFORGE_SOURCES CONFIGURE_DEPENDS
    "src/*.cpp"
)

add_library(monteforge STATIC ${MONTEFORGE_SOURCES})
target_include_directories(monteforge PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Main high-volume test executable. We list the test files we will grow to 35+
file(GLOB TEST_SOURCES CONFIGURE_DEPENDS "tests/test_*.cpp" "tests/*_extra.cpp")

add_executable(monteforge_tests
    tests/test_framework.cpp
    ${TEST_SOURCES}
)
target_include_directories(monteforge_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_link_libraries(monteforge_tests PRIVATE monteforge)

enable_testing()
add_test(NAME monteforge_suite COMMAND monteforge_tests)

# Examples (create stubs that will be filled)
add_executable(example_option_pricer examples/option_pricer.cpp)
target_link_libraries(example_option_pricer PRIVATE monteforge)

add_executable(example_highd_integration examples/highd_integration.cpp)
target_link_libraries(example_highd_integration PRIVATE monteforge)

add_executable(example_var_report examples/var_report.cpp)
target_link_libraries(example_var_report PRIVATE monteforge)

install(TARGETS monteforge ARCHIVE DESTINATION lib)
install(DIRECTORY include/monteforge DESTINATION include)
