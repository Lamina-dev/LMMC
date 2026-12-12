# LMMC Decimal / Numeric

## 构建与安装

仓库根目录直接使用 `src/numeric/` 的构建定义，由 Numeric 引入 Decimal，
再由 Decimal 引入 `LMMP`。生产目标为 `lmmc_numeric`、`lmmc_decimal`
和 `liblmmp`；不构建旧 `lmmc` 库。需要 CMake 3.26、C11/C++17
编译器及已检出的 `LMMP`，测试另需 Python 3。

在本仓库根目录执行：

```sh
cmake --preset strict-debug
cmake --build --preset strict-debug
ctest --preset strict-debug
cmake --preset package
cmake --build --preset package
```

预设使用 `build/sdk-*`，安装到 `build/sdk-package-install`。迁移时使用
全新的构建目录与安装前缀，保留历史缓存和安装目录；覆盖安装不会清除旧 SDK。

`BUILD_TESTING` 控制新测试；`LMMC_DECIMAL_BUILD_SHARED`、
`LMMC_NUMERIC_BUILD_SHARED` 控制共享或静态库；`LMMP_ASM` 选择汇编模式。

`cmake/LMMP.cmake` 复用上游 LMMP 的模块清单、机器参数和原始源码，
由父工程统一提供编译器、Debug/Release 配置及构建目录，支持
Ninja Multi-Config。LMMP 子仓库保持上游原样；安装导出的 include 路径
在 LMMC 的构建目标上处理。单独构建 LMMP 时仍使用其自身入口和配置。

旧 `LMMC_BUILD_TESTS`、`LMMC_BUILD_EXAMPLES`、`LMMC_BUILD_SHARED`、
`LMMC_ENABLE_*`、`LMMP_ROOT`、`LMMP_INCLUDE_DIR` 和 `LMMP_LIBRARY`
不再提供兼容配置或预编译后备路径。
Linux sanitizer 预设以 `-O1` 保留 Debug 断言和调试信息，并控制十进制
运算的插桩成本。GCC 的 `linux-asan-ubsan` 配置还需
`"-DLMMC_DECIMAL_TEST_PRELOAD=$(gcc -print-file-name=libasan.so)"`；
`linux-tsan` 使用 `libtsan.so`，供 Python 加载被检测的 Decimal 动态库。
预加载路径须指向实际共享库；若编译器返回链接器脚本，改用系统库目录中的
`libasan.so.N` 或 `libtsan.so.N`。

测试项、CTest 预设与 CI 命令均使用 `TIMEOUT=0`，测试运行至完成或人工取消。
CI 作业及验证脚本的显式限时已移除；托管运行器仍受平台自身的执行上限约束。

### 公共 decTest 输入

在仓库根目录运行 `python3 cmake/fetch_dectest.py build/dectest.zip`，
从 `https://speleotrove.com/decimal/dectest.zip` 获取原始公共语料。
目标文件必须尚不存在；脚本使用 `tests/decimal/dectest.py` 中固定的
SHA-256 校验下载内容，校验通过后才写入文件，不设置网络限时。
`--optional` 仅允许网络不可用时警告并成功退出，此时不创建目标文件；
默认模式下网络失败，以及两种模式下的完整性校验失败，均返回非零状态。
构建时用 `-DLMMC_DECIMAL_DECTEST_ARCHIVE=<下载文件路径>` 指定输入。
获取脚本的离线错误边界回归可用
`python3 -B cmake/test_fetch_dectest.py` 运行。

## 消费 SDK

```cmake
find_package(LMMCNumeric CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE LMMCNumeric::numeric)
```

仅需 Decimal 时使用 `find_package(LMMCDecimal CONFIG REQUIRED)` 与
`LMMCDecimal::decimal`。公开头文件统一放在 `include/lmmc/`，安装到
`lmmc/`；包配置和导出清单分别在 `cmake/decimal/` 与 `cmake/numeric/`。
消费示例分别在 `tests/decimal/package_consumer`、
`tests/numeric/package_consumer`。

旧 `lmmc.h`、旧 `lmmc_*` 数学接口、`LMMCConfig.cmake`、`LMMCTargets.cmake`
及 `LMMC::lmmc` 不再提供，也没有别名或旧实现后备路径。
新 C 接口使用 `lmmc_decimal_*` 和 `lmmc_numeric_*`；
同名 `lmmc/numeric.h`、`lmmc/numeric_scalar.h` 是新接口，不兼容旧声明。
LMMP 仍是独立依赖，未在此切换中删除其实现或接口。
单模块入口为 `cmake -S src/numeric ...` 与 `cmake -S src/decimal ...`。
`cmake/check_package.py --project numeric` 同时接受根目录和 `src/numeric/`
的构建目录；`--project decimal` 接受 `src/decimal/` 的构建目录。
该工具重新构建、安装到临时目录、迁移安装前缀并运行独立消费者。
数值 C 接口通过整数表示校验枚举选择器。未定义选择器返回
`LMMC_NUMERIC_INVALID_ARGUMENT`；回调返回未定义状态码时返回
`LMMC_NUMERIC_INTERNAL_INVARIANT`，失败时保留调用方的输出所有权。

## 许可证

详见 [LICENSE](LICENSE)。

## 贡献

- Lamina MP (LMMP) - Jecricho Knox - Lamina-dev
- All contributors are contributed to the Lamina project.

