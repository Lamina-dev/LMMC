cmake_minimum_required(VERSION 3.26)
project(LMMC LANGUAGES C CXX)

option(BUILD_TESTING "Build tests" ON)
option(LMMC_BUILD_TESTS "Build LMMC tests" ${PROJECT_IS_TOP_LEVEL})
if(BUILD_TESTING AND LMMC_BUILD_TESTS)
    include(CTest)
endif()

configure_file(Doxyfile.in Doxyfile @ONLY)
add_subdirectory(src/numeric)
