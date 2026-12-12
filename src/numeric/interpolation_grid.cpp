#include "interpolation_internal.hpp"

#include <algorithm>

extern "C" lmmc_numeric_array_result_t lmmc_numeric_interpolate_grid_q(
    const lmmc_numeric_grid_interpolation_request_t *request, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    using namespace lmmc::numeric::interpolation;
    return guarded<lmmc_numeric_array_result_t>([&] {
        std::uint32_t status = 0;
        Arithmetic output(context, status);
        if (!request) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        const auto &r = *request;
        std::size_t width;
        switch (enum_value(r.method)) {
        case LMMC_NUMERIC_INTERPOLATION_BILINEAR: width = 2; break;
        case LMMC_NUMERIC_INTERPOLATION_BICUBIC: width = 4; break;
        default: throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        }
        const auto limit = std::numeric_limits<std::size_t>::max();
        if (r.nx < width || r.ny < width || r.nx > limit / r.ny || r.value_count != r.nx * r.ny)
            throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        const auto sx = r.nx - width + 1, sy = r.ny - width + 1;
        if (sx > limit / width || sy > limit / width) throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        auto policy = working_context(*context, std::max(r.nx, r.ny));
        Arithmetic a(&policy, status);
        axis(a, r.x, r.nx); axis(a, r.y, r.ny);
        values(a, r.values, r.value_count);
        values(a, r.query_x, r.query_count); values(a, r.query_y, r.query_count);
        auto result = make_array(a, r.query_count);
        if (!r.query_count) return lmmc_numeric_array_result_t{LMMC_NUMERIC_OK, status, result.release()};
        Values wx(a, sx * width), wy(a, sy * width), bx(a, width), by(a, width), t(a, 4);
        for (std::size_t i = 0; i < sx; ++i) weights(a, r.x + i, width, wx, t, i * width);
        for (std::size_t i = 0; i < sy; ++i) weights(a, r.y + i, width, wy, t, i * width);
        for (std::size_t q = 0; q < r.query_count; ++q) {
            auto ix = interval(a, r.x, r.nx, r.query_x[q]);
            auto iy = interval(a, r.y, r.ny, r.query_y[q]);
            if (width == 4) {
                ix = std::min(ix ? ix - 1 : 0, sx - 1);
                iy = std::min(iy ? iy - 1 : 0, sy - 1);
            }
            basis(a, r.x + ix, width, wx, ix * width, r.query_x[q], bx, t);
            basis(a, r.y + iy, width, wy, iy * width, r.query_y[q], by, t);
            a.integer(t[3], 0);
            for (std::size_t i = 0; i < width; ++i) {
                a.integer(t[2], 0);
                for (std::size_t j = 0; j < width; ++j)
                    a.fma(t[2], by[j], r.values[(ix + i) * r.ny + iy + j], t[2]);
                a.fma(t[3], bx[i], t[2], t[3]);
            }
            output.round(result->values[q], t[3]);
        }
        return lmmc_numeric_array_result_t{LMMC_NUMERIC_OK, status, result.release()};
    });
}
