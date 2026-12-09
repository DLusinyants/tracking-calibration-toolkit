// Unit tests for the header-only C++ core (no framework needed).
#include <cmath>
#include <cstdio>
#include <random>

#include "trackcal/core.hpp"

using namespace trackcal;

static int failures = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                 \
        }                                                               \
    } while (0)

static Transform random_transform(std::mt19937& rng) {
    std::normal_distribution<double> n(0, 1);
    std::uniform_real_distribution<double> u(-200, 200);
    double w = n(rng), x = n(rng), y = n(rng), z = n(rng);
    const double q = std::sqrt(w * w + x * x + y * y + z * z);
    w /= q; x /= q; y /= q; z /= q;
    Transform T;
    T.R = {{{1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)},
            {2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)},
            {2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)}}};
    T.t = {u(rng), u(rng), u(rng)};
    return T;
}

static double det3(const Mat3& R) {
    return R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1]) -
           R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0]) +
           R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]);
}

static void test_paired_point_exact() {
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> u(-50, 50);
    for (int trial = 0; trial < 50; ++trial) {
        const Transform T = random_transform(rng);
        std::vector<Vec3> src, dst;
        for (int i = 0; i < 5; ++i) {
            src.push_back({u(rng), u(rng), u(rng)});
            dst.push_back(T.apply(src.back()));
        }
        const Transform E = paired_point(src, dst);
        CHECK(fre(E, src, dst) < 1e-9);
        CHECK(std::fabs(det3(E.R) - 1.0) < 1e-12);
    }
}

static void test_paired_point_rejects_reflection() {
    std::vector<Vec3> src{{0, 0, 0}, {50, 0, 0}, {0, 80, 0}, {10, 20, 30}};
    std::vector<Vec3> mirrored;
    for (auto p : src) mirrored.push_back({-p[0], p[1], p[2]});
    CHECK(det3(paired_point(src, mirrored).R) > 0.999);
}

static void test_pivot_calibration() {
    std::mt19937 rng(2);
    const Vec3 tip{1.0, -2.0, -170.0}, pivot{10.0, 20.0, -1000.0};
    std::vector<Transform> poses;
    for (int i = 0; i < 40; ++i) {
        Transform T = random_transform(rng);
        // Shift each random pose so the tool tip lands exactly on the pivot.
        const Vec3 tip_world = T.apply(tip);
        for (int a = 0; a < 3; ++a) T.t[a] += pivot[a] - tip_world[a];
        poses.push_back(T);
    }
    const PivotResult r = pivot_calibration(poses);
    CHECK(dist(r.tip_in_tool, tip) < 1e-6);
    CHECK(dist(r.pivot_in_world, pivot) < 1e-6);
    CHECK(r.rms_mm < 1e-6);
}

static void test_identify_shuffled_array() {
    std::mt19937 rng(3);
    const std::vector<Vec3> geo{{0, 0, 0}, {50, 0, 0}, {0, 85, 0}, {32, 40, 20}};
    const Transform T = random_transform(rng);
    std::vector<Vec3> pts;
    for (auto& g : geo) pts.push_back(T.apply(g));
    pts.push_back({500, 500, 500});           // a stray reflection
    std::vector<Vec3> shuffled{pts[3], pts[4], pts[0], pts[2], pts[1]};
    const Detection d = identify(shuffled, geo);
    CHECK(d.found);
    CHECK(d.indices == std::vector<int>({2, 4, 3, 0}));
    CHECK(d.fre_mm < 1e-9);
}

int main() {
    test_paired_point_exact();
    test_paired_point_rejects_reflection();
    test_pivot_calibration();
    test_identify_shuffled_array();
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all C++ core tests passed\n");
    return 0;
}
