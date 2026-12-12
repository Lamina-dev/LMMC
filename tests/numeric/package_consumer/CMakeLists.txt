cmake_minimum_required(VERSION 3.26)
project(NumericConsumer LANGUAGES C CXX)
find_package(LMMCNumeric CONFIG REQUIRED)
add_executable(numeric_consumer main.c)
target_link_libraries(numeric_consumer PRIVATE LMMCNumeric::numeric)
set_target_properties(numeric_consumer PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
