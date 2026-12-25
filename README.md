# LMMC

LMMC 是 Lamina 的高精度数值计算库，提供 C 接口。

- **Decimal**：十进制运算，可指定有效位数、指数范围和舍入方式。
- **Numeric**：实数和复数函数、矩阵分解、数值积分、常微分方程和统计计算。

## 编译

需要 CMake 3.26 以上、Ninja 和支持 C11、C++17 的 GCC 或 Clang。

```sh
git clone --recurse-submodules https://github.com/Lamina-dev/LMMC.git
cd LMMC
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

## 示例

计算 $(1+2^{-52})(1-2^{-52})-1$ 时，如果先把乘积舍入到 15 位有效数字，就会得到 1，减去 1 后结果为零。`lmmc_decimal_fma_q` 把乘加放在一起计算，最后只舍入一次，得到 `-4.93038065763132E-32`。

[乘加示例](tests/decimal/package_consumer/main.c) · [数值计算示例](tests/numeric/package_consumer/main.c) · [头文件](include/lmmc/)

## 测试

另需 Python 3。以下命令会下载并编译用于比对的 libmpdec。

```sh
export LMMC_DECIMAL_REFERENCE_LIBRARY="$(python3 cmake/build_decimal_reference.py --output-dir build/mpdec)"
cmake --preset strict-debug
cmake --build --preset strict-debug
ctest --preset strict-debug
```

多精度整数运算使用 Jecricho Knox 开发的 [LMMP](https://github.com/Lamina-dev/LMMP)。
