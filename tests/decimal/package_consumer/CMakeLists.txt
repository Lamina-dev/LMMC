cmake_minimum_required(VERSION 3.26)
project(DecimalConsumer LANGUAGES C)
find_package(LMMCDecimal CONFIG REQUIRED)
add_executable(decimal_consumer main.c)
target_link_libraries(decimal_consumer PRIVATE LMMCDecimal::decimal)
set_target_properties(decimal_consumer PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
