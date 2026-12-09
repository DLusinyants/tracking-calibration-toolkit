// C ABI over the header-only core so Python (ctypes) and other languages can call it.
#include <exception>
#include <vector>

#include "trackcal/core.hpp"

#if defined(_WIN32)
#define TC_API extern "C" __declspec(dllexport)
#else
#define TC_API extern "C" __attribute__((visibility("default")))
#endif

using namespace trackcal;

namespace {
std::vector<Vec3> to_points(const double* xyz, int n) {
    std::vector<Vec3> v(n);
    for (int i = 0; i < n; ++i) v[i] = {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
    return v;
}
}  // namespace

// source, target: n x 3 (row-major). T_out: 4x4 row-major. Returns 0 on success.
TC_API int tc_paired_point(const double* source, const double* target, int n, double* T_out,
                           double* fre_out) {
    try {
        const auto s = to_points(source, n), t = to_points(target, n);
        const Transform T = paired_point(s, t);
        const auto a = T.to_array();
        for (int i = 0; i < 16; ++i) T_out[i] = a[i];
        if (fre_out) *fre_out = fre(T, s, t);
        return 0;
    } catch (const std::exception&) {
        return 1;
    }
}

// poses: n x 16 (each a row-major 4x4). Outputs tip (3), pivot (3), rms.
TC_API int tc_pivot_calibration(const double* poses, int n, double* tip, double* pivot, double* rms) {
    try {
        std::vector<Transform> P;
        for (int i = 0; i < n; ++i) P.push_back(Transform::from_array(poses + 16 * i));
        const PivotResult r = pivot_calibration(P);
        for (int a = 0; a < 3; ++a) { tip[a] = r.tip_in_tool[a]; pivot[a] = r.pivot_in_world[a]; }
        *rms = r.rms_mm;
        return 0;
    } catch (const std::exception&) {
        return 1;
    }
}

// Returns 0 if found, 2 if not found (FRE above limit), 1 on error.
TC_API int tc_identify(const double* points, int n_points, const double* geometry, int n_geom,
                       double max_fre, int* indices_out, double* T_out, double* fre_out) {
    try {
        const Detection d = identify(to_points(points, n_points), to_points(geometry, n_geom), max_fre);
        if (d.indices.empty()) return 2;
        for (int i = 0; i < n_geom; ++i) indices_out[i] = d.indices[i];
        const auto a = d.pose.to_array();
        for (int i = 0; i < 16; ++i) T_out[i] = a[i];
        *fre_out = d.fre_mm;
        return d.found ? 0 : 2;
    } catch (const std::exception&) {
        return 1;
    }
}

TC_API const char* tc_version() { return "trackcal_native 0.1.0"; }
