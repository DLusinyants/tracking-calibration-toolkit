// Header-only C++17 core of the tracking calibration toolkit:
// paired-point registration (Horn's quaternion method), pivot calibration and
// marker-array identification. No third-party dependencies.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace trackcal {

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<std::array<double, 3>, 3>;

// 4x4 homogeneous rigid transform, row-major.
struct Transform {
    Mat3 R{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    Vec3 t{0, 0, 0};

    Vec3 apply(const Vec3& p) const {
        Vec3 q{};
        for (int r = 0; r < 3; ++r) q[r] = R[r][0] * p[0] + R[r][1] * p[1] + R[r][2] * p[2] + t[r];
        return q;
    }
    std::array<double, 16> to_array() const {
        return {R[0][0], R[0][1], R[0][2], t[0], R[1][0], R[1][1], R[1][2], t[1],
                R[2][0], R[2][1], R[2][2], t[2], 0, 0, 0, 1};
    }
    static Transform from_array(const double* m) {
        Transform T;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) T.R[r][c] = m[4 * r + c];
            T.t[r] = m[4 * r + 3];
        }
        return T;
    }
};

inline double dist(const Vec3& a, const Vec3& b) {
    return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                     (a[2] - b[2]) * (a[2] - b[2]));
}

// ---------------------------------------------------------------------------
// Small dense helpers
// ---------------------------------------------------------------------------

// Eigen-decomposition of a symmetric NxN matrix by cyclic Jacobi rotations.
// Returns eigenvalues; eigenvectors are the columns of V.
template <int N>
std::array<double, N> jacobi_eigen(std::array<std::array<double, N>, N> A,
                                   std::array<std::array<double, N>, N>& V) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) V[i][j] = i == j ? 1.0 : 0.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0;
        for (int p = 0; p < N; ++p)
            for (int q = p + 1; q < N; ++q) off += A[p][q] * A[p][q];
        if (off < 1e-24) break;
        for (int p = 0; p < N; ++p)
            for (int q = p + 1; q < N; ++q) {
                if (std::fabs(A[p][q]) < 1e-300) continue;
                const double theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
                const double t = (theta >= 0 ? 1.0 : -1.0) /
                                 (std::fabs(theta) + std::sqrt(theta * theta + 1));
                const double c = 1 / std::sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < N; ++k) {
                    const double akp = A[k][p], akq = A[k][q];
                    A[k][p] = c * akp - s * akq;
                    A[k][q] = s * akp + c * akq;
                }
                for (int k = 0; k < N; ++k) {
                    const double apk = A[p][k], aqk = A[q][k];
                    A[p][k] = c * apk - s * aqk;
                    A[q][k] = s * apk + c * aqk;
                }
                for (int k = 0; k < N; ++k) {
                    const double vkp = V[k][p], vkq = V[k][q];
                    V[k][p] = c * vkp - s * vkq;
                    V[k][q] = s * vkp + c * vkq;
                }
            }
    }
    std::array<double, N> w{};
    for (int i = 0; i < N; ++i) w[i] = A[i][i];
    return w;
}

// Solve a small symmetric positive-definite system by Cholesky decomposition.
template <int N>
std::array<double, N> cholesky_solve(std::array<std::array<double, N>, N> A, std::array<double, N> b) {
    for (int j = 0; j < N; ++j) {
        double s = A[j][j];
        for (int k = 0; k < j; ++k) s -= A[j][k] * A[j][k];
        if (s <= 0) throw std::runtime_error("matrix not positive definite (degenerate input)");
        A[j][j] = std::sqrt(s);
        for (int i = j + 1; i < N; ++i) {
            double v = A[i][j];
            for (int k = 0; k < j; ++k) v -= A[i][k] * A[j][k];
            A[i][j] = v / A[j][j];
        }
    }
    for (int i = 0; i < N; ++i) {           // forward: L y = b
        for (int k = 0; k < i; ++k) b[i] -= A[i][k] * b[k];
        b[i] /= A[i][i];
    }
    for (int i = N - 1; i >= 0; --i) {      // back: L^T x = y
        for (int k = i + 1; k < N; ++k) b[i] -= A[k][i] * b[k];
        b[i] /= A[i][i];
    }
    return b;
}

// ---------------------------------------------------------------------------
// Paired-point registration (Horn 1987, closed-form unit quaternion)
// ---------------------------------------------------------------------------

// Least-squares rigid T with T(source[i]) ~= target[i]. Never returns a reflection.
inline Transform paired_point(const std::vector<Vec3>& source, const std::vector<Vec3>& target) {
    const size_t n = source.size();
    if (n < 3 || target.size() != n) throw std::invalid_argument("need >= 3 paired points");
    Vec3 cs{0, 0, 0}, ct{0, 0, 0};
    for (size_t i = 0; i < n; ++i)
        for (int a = 0; a < 3; ++a) { cs[a] += source[i][a] / n; ct[a] += target[i][a] / n; }

    double S[3][3] = {};
    for (size_t i = 0; i < n; ++i)
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) S[r][c] += (source[i][r] - cs[r]) * (target[i][c] - ct[c]);

    const double Sxx = S[0][0], Sxy = S[0][1], Sxz = S[0][2];
    const double Syx = S[1][0], Syy = S[1][1], Syz = S[1][2];
    const double Szx = S[2][0], Szy = S[2][1], Szz = S[2][2];
    std::array<std::array<double, 4>, 4> N{{
        {Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx},
        {Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz},
        {Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy},
        {Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz}}};
    std::array<std::array<double, 4>, 4> V{};
    const auto w = jacobi_eigen<4>(N, V);
    const int best = static_cast<int>(std::max_element(w.begin(), w.end()) - w.begin());
    double q0 = V[0][best], qx = V[1][best], qy = V[2][best], qz = V[3][best];
    const double qn = std::sqrt(q0 * q0 + qx * qx + qy * qy + qz * qz);
    q0 /= qn; qx /= qn; qy /= qn; qz /= qn;

    Transform T;
    T.R = {{{q0 * q0 + qx * qx - qy * qy - qz * qz, 2 * (qx * qy - q0 * qz), 2 * (qx * qz + q0 * qy)},
            {2 * (qy * qx + q0 * qz), q0 * q0 - qx * qx + qy * qy - qz * qz, 2 * (qy * qz - q0 * qx)},
            {2 * (qz * qx - q0 * qy), 2 * (qz * qy + q0 * qx), q0 * q0 - qx * qx - qy * qy + qz * qz}}};
    for (int r = 0; r < 3; ++r)
        T.t[r] = ct[r] - (T.R[r][0] * cs[0] + T.R[r][1] * cs[1] + T.R[r][2] * cs[2]);
    return T;
}

inline double fre(const Transform& T, const std::vector<Vec3>& source, const std::vector<Vec3>& target) {
    double s = 0;
    for (size_t i = 0; i < source.size(); ++i) {
        const double d = dist(T.apply(source[i]), target[i]);
        s += d * d;
    }
    return std::sqrt(s / source.size());
}

// ---------------------------------------------------------------------------
// Pivot calibration
// ---------------------------------------------------------------------------

struct PivotResult {
    Vec3 tip_in_tool;
    Vec3 pivot_in_world;
    double rms_mm;
};

// For each tracked pose R_i p_tip + t_i = p_pivot. Solved via the 6x6 normal
// equations of the stacked system [R_i  -I] x = -t_i.
inline PivotResult pivot_calibration(const std::vector<Transform>& poses) {
    if (poses.size() < 3) throw std::invalid_argument("need >= 3 poses");
    std::array<std::array<double, 6>, 6> AtA{};
    std::array<double, 6> Atb{};
    for (const auto& P : poses) {
        for (int r = 0; r < 3; ++r) {
            double row[6] = {P.R[r][0], P.R[r][1], P.R[r][2], 0, 0, 0};
            row[3 + r] = -1.0;
            const double b = -P.t[r];
            for (int i = 0; i < 6; ++i) {
                Atb[i] += row[i] * b;
                for (int j = 0; j < 6; ++j) AtA[i][j] += row[i] * row[j];
            }
        }
    }
    const auto x = cholesky_solve<6>(AtA, Atb);
    PivotResult res{{x[0], x[1], x[2]}, {x[3], x[4], x[5]}, 0.0};
    double s = 0;
    for (const auto& P : poses) s += std::pow(dist(P.apply(res.tip_in_tool), res.pivot_in_world), 2);
    res.rms_mm = std::sqrt(s / poses.size());
    return res;
}

// ---------------------------------------------------------------------------
// Marker-array identification
// ---------------------------------------------------------------------------

struct Detection {
    bool found = false;
    std::vector<int> indices;   // detected point index for each geometry marker
    Transform pose;             // array frame -> camera frame
    double fre_mm = std::numeric_limits<double>::infinity();
};

// Find the labelling of `points` whose inter-marker distances best match
// `geometry`, by depth-first search with pruning on the worst distance error.
inline Detection identify(const std::vector<Vec3>& points, const std::vector<Vec3>& geometry,
                          double max_fre_mm = 1.0) {
    Detection det;
    const int n = static_cast<int>(geometry.size()), m = static_cast<int>(points.size());
    if (m < n || n < 3) return det;

    std::vector<int> cur, best;
    std::vector<char> used(m, 0);
    double best_cost = std::numeric_limits<double>::infinity();

    // Recursive search. `worst` is the largest distance mismatch so far.
    struct Search {
        const std::vector<Vec3>& pts; const std::vector<Vec3>& geo;
        std::vector<int>& cur; std::vector<int>& best; std::vector<char>& used; double& best_cost;
        void run(int k, double worst) {
            if (worst >= best_cost) return;
            if (k == static_cast<int>(geo.size())) { best_cost = worst; best = cur; return; }
            for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
                if (used[i]) continue;
                double w = worst;
                for (int j = 0; j < k && w < best_cost; ++j)
                    w = std::max(w, std::fabs(dist(pts[i], pts[cur[j]]) - dist(geo[k], geo[j])));
                if (w >= best_cost) continue;
                used[i] = 1; cur.push_back(i);
                run(k + 1, w);
                cur.pop_back(); used[i] = 0;
            }
        }
    } search{points, geometry, cur, best, used, best_cost};
    search.run(0, 0.0);
    if (best.empty()) return det;

    std::vector<Vec3> matched;
    for (int i : best) matched.push_back(points[i]);
    det.pose = paired_point(geometry, matched);
    det.fre_mm = fre(det.pose, geometry, matched);
    det.indices = best;
    det.found = det.fre_mm <= max_fre_mm;
    return det;
}

}  // namespace trackcal
