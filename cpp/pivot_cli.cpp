// Command-line pivot calibration from a CSV of tracked tool poses.
//
//   pivot_calibrate poses.csv
//
// Each non-empty line holds one pose: either 16 numbers (row-major 4x4) or 7
// numbers "tx,ty,tz,qw,qx,qy,qz" (translation in mm + unit quaternion), the
// format most optical trackers export. Lines starting with '#' are ignored.

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "trackcal/core.hpp"

using namespace trackcal;

static Transform from_quaternion(double tx, double ty, double tz, double w, double x, double y, double z) {
    const double n = std::sqrt(w * w + x * x + y * y + z * z);
    w /= n; x /= n; y /= n; z /= n;
    Transform T;
    T.R = {{{1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)},
            {2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)},
            {2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)}}};
    T.t = {tx, ty, tz};
    return T;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s poses.csv\n", argv[0]);
        return 2;
    }
    std::ifstream in(argv[1]);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 2;
    }
    std::vector<Transform> poses;
    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        if (line.empty() || line[0] == '#') continue;
        for (char& c : line) if (c == ',' || c == ';' || c == '\t') c = ' ';
        std::istringstream ss(line);
        std::vector<double> v;
        double x;
        while (ss >> x) v.push_back(x);
        if (v.size() == 16) poses.push_back(Transform::from_array(v.data()));
        else if (v.size() == 7) poses.push_back(from_quaternion(v[0], v[1], v[2], v[3], v[4], v[5], v[6]));
        else if (!v.empty()) {
            std::fprintf(stderr, "line %d: expected 7 or 16 numbers, got %zu\n", lineno, v.size());
            return 1;
        }
    }
    try {
        const PivotResult r = pivot_calibration(poses);
        std::printf("poses          : %zu\n", poses.size());
        std::printf("tip in tool    : %.3f %.3f %.3f mm\n", r.tip_in_tool[0], r.tip_in_tool[1], r.tip_in_tool[2]);
        std::printf("pivot in world : %.3f %.3f %.3f mm\n", r.pivot_in_world[0], r.pivot_in_world[1], r.pivot_in_world[2]);
        std::printf("RMS residual   : %.3f mm  (%s)\n", r.rms_mm, r.rms_mm < 0.75 ? "PASS" : "CHECK DIVOT / MARKERS");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "calibration failed: %s\n", e.what());
        return 1;
    }
    return 0;
}
