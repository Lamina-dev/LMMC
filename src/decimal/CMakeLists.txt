cmake_minimum_required(VERSION 3.26)
project(LMMCDecimal LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
option(BUILD_TESTING "Build tests" ON)
option(LMMC_BUILD_TESTS "Build LMMC tests" ${PROJECT_IS_TOP_LEVEL})
option(LMMC_DECIMAL_BUILD_SHARED "Build the shared Decimal library" ON)
option(LMMC_DECIMAL_WARNINGS_AS_ERRORS "Treat Decimal warnings as errors" OFF)
set(LMMC_DECIMAL_DECTEST_ARCHIVE "" CACHE FILEPATH
    "Pinned public decTest archive for optional reference tests")
set(LMMC_DECIMAL_TEST_PRELOAD "" CACHE FILEPATH
    "Sanitizer runtime preloaded by Python reference tests")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/lib")
get_filename_component(_lmmc_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(_decimal_lmmp_root "${_lmmc_root}/LMMP")
set(_decimal_owns_lmmp OFF)
if(NOT TARGET lmmp)
    include("${_lmmc_root}/cmake/LMMP.cmake")
    set(_decimal_owns_lmmp ON)
endif()

set(_decimal_sources
    context.c memory.c natural.c coefficient.c
    value.c round.c arithmetic.c binary64.c
    compare.c quantum.c digits.c integer.c
    roots.c transcend.c convert.c inspect.c)
if(LMMC_DECIMAL_BUILD_SHARED)
    add_library(lmmc_decimal SHARED ${_decimal_sources})
else()
    add_library(lmmc_decimal STATIC ${_decimal_sources})
    target_compile_definitions(lmmc_decimal PUBLIC LMMC_DECIMAL_STATIC_DEFINE)
endif()
add_library(LMMCDecimal::decimal ALIAS lmmc_decimal)
set_target_properties(lmmc_decimal PROPERTIES
    EXPORT_NAME decimal
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO
    C_VISIBILITY_PRESET hidden POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(lmmc_decimal PRIVATE LMMC_DECIMAL_BUILD)
target_include_directories(lmmc_decimal
    PUBLIC $<BUILD_INTERFACE:${_lmmc_root}/include>
           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE "${_decimal_lmmp_root}/include")
target_link_libraries(lmmc_decimal PRIVATE lmmp)
if(WIN32)
    target_compile_definitions(lmmc_decimal PRIVATE LMMP_WINDOWS)
elseif(APPLE)
    set_target_properties(lmmc_decimal PROPERTIES
        MACOSX_RPATH ON INSTALL_NAME_DIR "@rpath" INSTALL_RPATH "@loader_path")
else()
    set_target_properties(lmmc_decimal PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()

target_compile_options(lmmc_decimal PRIVATE -Wall -Wextra -Wpedantic)
if(LMMC_DECIMAL_WARNINGS_AS_ERRORS)
    target_compile_options(lmmc_decimal PRIVATE -Werror)
endif()

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${_lmmc_root}/cmake/decimal/public_symbols.txt")
file(STRINGS "${_lmmc_root}/cmake/decimal/public_symbols.txt" _decimal_symbols
    REGEX "^lmmc_decimal_[A-Za-z0-9_]+$")
if(LMMC_DECIMAL_BUILD_SHARED)
    if(WIN32)
        set(_exports "${CMAKE_CURRENT_BINARY_DIR}/decimal.def")
        file(WRITE "${_exports}" "EXPORTS\n")
        foreach(_symbol IN LISTS _decimal_symbols)
            file(APPEND "${_exports}" "    ${_symbol}\n")
        endforeach()
        target_sources(lmmc_decimal PRIVATE "${_exports}")
    elseif(APPLE)
        set(_exports "${CMAKE_CURRENT_BINARY_DIR}/decimal.exports")
        file(WRITE "${_exports}" "")
        foreach(_symbol IN LISTS _decimal_symbols)
            file(APPEND "${_exports}" "_${_symbol}\n")
        endforeach()
        target_link_options(lmmc_decimal PRIVATE "LINKER:-exported_symbols_list,${_exports}")
    else()
        set(_exports "${CMAKE_CURRENT_BINARY_DIR}/decimal.map")
        file(WRITE "${_exports}" "{\n  global:\n")
        foreach(_symbol IN LISTS _decimal_symbols)
            file(APPEND "${_exports}" "    ${_symbol};\n")
        endforeach()
        file(APPEND "${_exports}" "  local: *;\n};\n")
        target_link_options(lmmc_decimal PRIVATE "LINKER:--version-script,${_exports}")
    endif()
    set_property(TARGET lmmc_decimal APPEND PROPERTY LINK_DEPENDS "${_exports}")
endif()

if(_decimal_owns_lmmp)
    install(TARGETS lmmc_decimal liblmmp EXPORT LMMCDecimalTargets
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(FILES
        "${_lmmc_root}/include/lmmc/decimal_context.h" "${_lmmc_root}/include/lmmc/decimal_memory.h"
        "${_lmmc_root}/include/lmmc/decimal.h" "${_lmmc_root}/include/lmmc/decimal_binary64.h"
        "${_lmmc_root}/include/lmmc/decimal_compare.h" "${_lmmc_root}/include/lmmc/decimal_quantum.h"
        "${_lmmc_root}/include/lmmc/decimal_digits.h" "${_lmmc_root}/include/lmmc/decimal_integer.h"
        "${_lmmc_root}/include/lmmc/decimal_roots.h" "${_lmmc_root}/include/lmmc/decimal_transcend.h"
        "${_lmmc_root}/include/lmmc/decimal_convert.h"
        "${_lmmc_root}/include/lmmc/decimal_inspect.h" "${_lmmc_root}/include/lmmc/decimal_arithmetic.h"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/lmmc)
    install(EXPORT LMMCDecimalTargets NAMESPACE LMMCDecimal::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/LMMCDecimal)
    configure_package_config_file("${_lmmc_root}/cmake/decimal/LMMCDecimalConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/LMMCDecimalConfig.cmake"
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/LMMCDecimal)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/LMMCDecimalConfig.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/LMMCDecimal)
endif()

if(BUILD_TESTING AND LMMC_BUILD_TESTS)
    enable_testing()
    foreach(_name context value round arithmetic binary64 compare quantum digits integer
                  roots transcend convert memory inspect fused_products)
        add_executable(test_decimal_${_name} "${_lmmc_root}/tests/decimal/test_${_name}.c")
        target_link_libraries(test_decimal_${_name} PRIVATE lmmc_decimal)
    endforeach()
    add_executable(test_decimal_natural "${_lmmc_root}/tests/decimal/test_natural.c" natural.c)
    add_executable(test_decimal_coefficient
        "${_lmmc_root}/tests/decimal/test_coefficient.c" coefficient.c natural.c)
    foreach(_name natural coefficient)
        target_include_directories(test_decimal_${_name} PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}" "${_lmmc_root}/include" "${_decimal_lmmp_root}/include")
        target_link_libraries(test_decimal_${_name} PRIVATE lmmp)
        if(WIN32)
            target_compile_definitions(test_decimal_${_name} PRIVATE LMMP_WINDOWS)
        endif()
    endforeach()
    foreach(_test test_decimal_context test_decimal_natural test_decimal_coefficient
                  test_decimal_value test_decimal_round test_decimal_arithmetic test_decimal_binary64
                  test_decimal_compare test_decimal_quantum test_decimal_digits test_decimal_integer
                  test_decimal_roots test_decimal_transcend
                  test_decimal_convert test_decimal_memory test_decimal_inspect test_decimal_fused_products)
        set_target_properties(${_test} PROPERTIES
            C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
        target_compile_options(${_test} PRIVATE -Wall -Wextra -Wpedantic)
        if(LMMC_DECIMAL_WARNINGS_AS_ERRORS)
            target_compile_options(${_test} PRIVATE -Werror)
        endif()
        add_test(NAME ${_test} COMMAND ${_test})
        set_tests_properties(${_test} PROPERTIES TIMEOUT 0
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:lmmp>")
    endforeach()
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/context_header.cpp"
        "#include <lmmc/decimal_binary64.h>\n"
        "#include <lmmc/decimal_compare.h>\n"
        "#include <lmmc/decimal_quantum.h>\n"
        "#include <lmmc/decimal_digits.h>\n"
        "#include <lmmc/decimal_integer.h>\n"
        "#include <lmmc/decimal_roots.h>\n"
        "#include <lmmc/decimal_transcend.h>\n"
        "#include <lmmc/decimal_convert.h>\n"
        "#include <lmmc/decimal_inspect.h>\n"
        "#include <lmmc/decimal_arithmetic.h>\n")
    add_library(decimal_header_cpp OBJECT "${CMAKE_CURRENT_BINARY_DIR}/context_header.cpp")
    target_link_libraries(decimal_header_cpp PRIVATE lmmc_decimal)
    target_compile_features(decimal_header_cpp PRIVATE cxx_std_17)
    if(LMMC_DECIMAL_BUILD_SHARED)
        find_package(Python3 COMPONENTS Interpreter REQUIRED)
        add_test(NAME test_decimal_fetch_dectest COMMAND "${Python3_EXECUTABLE}" -B
            "${_lmmc_root}/cmake/test_fetch_dectest.py")
        set_tests_properties(test_decimal_fetch_dectest PROPERTIES TIMEOUT 0)
        get_filename_component(_decimal_compiler_directory "${CMAKE_C_COMPILER}" DIRECTORY)
        add_test(NAME test_decimal_primitives COMMAND "${Python3_EXECUTABLE}" -B
            "${_lmmc_root}/tests/decimal/verify.py" "$<TARGET_FILE:lmmc_decimal>"
            --primitives --runtime-directory "${_decimal_compiler_directory}"
            --runtime-directory "$<TARGET_FILE_DIR:lmmp>")
        add_test(NAME test_decimal_reference COMMAND "${Python3_EXECUTABLE}"
            "${_lmmc_root}/tests/decimal/verify.py" "$<TARGET_FILE:lmmc_decimal>"
            --failures "${CMAKE_CURRENT_BINARY_DIR}/reference-failures.json"
            --runtime-directory "${_decimal_compiler_directory}"
            --runtime-directory "$<TARGET_FILE_DIR:lmmp>")
        set_tests_properties(test_decimal_reference PROPERTIES TIMEOUT 0)
        if(LMMC_DECIMAL_TEST_PRELOAD)
            set_tests_properties(test_decimal_reference test_decimal_primitives PROPERTIES
                ENVIRONMENT "LD_PRELOAD=${LMMC_DECIMAL_TEST_PRELOAD}")
        endif()
        if(LMMC_DECIMAL_DECTEST_ARCHIVE)
            add_test(NAME test_decimal_dectest COMMAND "${Python3_EXECUTABLE}"
                "${_lmmc_root}/tests/decimal/dectest.py" "$<TARGET_FILE:lmmc_decimal>"
                "${LMMC_DECIMAL_DECTEST_ARCHIVE}"
                --failures "${CMAKE_CURRENT_BINARY_DIR}/dectest-failures.json"
                --runtime-directory "${_decimal_compiler_directory}"
                --runtime-directory "$<TARGET_FILE_DIR:lmmp>")
            set_tests_properties(test_decimal_dectest PROPERTIES TIMEOUT 0)
            if(LMMC_DECIMAL_TEST_PRELOAD)
                set_tests_properties(test_decimal_dectest PROPERTIES
                    ENVIRONMENT "LD_PRELOAD=${LMMC_DECIMAL_TEST_PRELOAD}")
            endif()
        endif()
    endif()
endif()
