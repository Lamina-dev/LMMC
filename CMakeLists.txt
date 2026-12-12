cmake_minimum_required(VERSION 3.26)
project(LMMC LANGUAGES C CXX)

option(BUILD_TESTING "Build SDK tests" OFF)
include(CTest)

configure_file(Doxyfile.in Doxyfile @ONLY)
add_subdirectory(src/numeric)
