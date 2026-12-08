// ============================================================================
//  main_v3_reference.cpp — reference run for the main_v3 comparison
// ============================================================================
//
//  This is the D2Q9 moment/Pull solver from main_v3.cpp, unchanged in its
//  numerical update, with two modifications:
//    1. the default run length is 100 steps (the compared window);
//    2. after the loop it dumps rho, ux, uy as float64 so the OpenCAL
//       comparison program can read them.
//
//  Output layout: int32 nx, int32 ny, then rho[nx*ny], ux[nx*ny], uy[nx*ny]
//  with index = x + nx * y (the same linear order main_v3 uses).

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>

using real_t = double;

// D2Q9 离散速度集常量
constexpr int NNeighbor = 9;
constexpr std::array<int8_t, NNeighbor> cx{
    {0, 1, -1, 0, 0, 1, -1, -1, 1}
};

constexpr std::array<int8_t, NNeighbor> cy{
    {0, 0, 0, 1, -1, 1, 1, -1, -1},
};

constexpr std::array<int, NNeighbor> opp{0, 2, 1, 4, 3, 7, 8, 5, 6};
constexpr std::array<real_t, NNeighbor> weight{
    4.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0,
    1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0
};

// 1. 集中配置管理（由 Re 自动反推粘度与松弛时间）
struct SimConfig {
    int nx = 400;
    int ny = 400;
    int max_steps = 100;      // 只跑 100 步用于对比
    int output_interval = 500;
    int force_interval = 10;

    real_t u_in = 0.08;      // 来流特征速度（格子单位，需满足 Ma < 0.3）
    real_t Re = 150.0;       // 目标雷诺数
    real_t rho0 = 1.0;       // 参考密度

    int cyl_x = 80;          // 圆柱圆心 X
    int cyl_y = 200;         // 圆柱圆心 Y
    int cyl_r = 10;          // 圆柱半径 R

    // 派生物理量
    real_t D() const { return 2.0 * cyl_r; }
    real_t nu() const { return (u_in * D()) / Re; }
    real_t tau() const { return 3.0 * nu() + 0.5; }
    real_t omega() const { return 1.0 / tau(); }
};

struct Circle {
    int x, y, r;
    bool contains(int m, int n) const {
        return (m - x) * (m - x) + (n - y) * (n - y) <= r * r;
    }
};

struct Index {
    int x, y;
    bool is_valid(int nx, int ny) const {
        return x >= 0 && x < nx && y >= 0 && y < ny;
    }
};

class Mesh {
public:
    Mesh(int nx, int ny) : _nx(nx), _ny(ny) {}

    int nx() const { return _nx; }
    int ny() const { return _ny; }

    // Pull 模式专用：寻找从上游邻居拉取数据时的源格点坐标（y方向周期性边界）
    Index source_index(int x, int y, int i) const {
        return {x - cx[i], (y - cy[i] + _ny) % _ny};
    }

    int index(int x, int y, int i) const {
        return i * (_nx * _ny) + y * _nx + x;
    }

private:
    int _nx, _ny;
};

// SoA (Structure of Arrays) 内存布局容器
template<typename T>
class Field {
public:
    Field(const Mesh& mesh, int n_components)
        : _mesh(mesh), _data(mesh.nx() * mesh.ny() * n_components, T{}) {}

    const T& operator()(int x, int y, int i = 0) const {
        return _data[_mesh.index(x, y, i)];
    }

    T& operator()(int x, int y, int i = 0) {
        return _data[_mesh.index(x, y, i)];
    }

    Field<T>& operator=(const Field<T>& other)
    {
        if(this == &other) return *this;

        _data = other._data;

        return *this;
    }

    std::vector<T>& data() { return _data; }

private:
    const Mesh& _mesh;
    std::vector<T> _data;
};

// 2. 封装求解器类，消除全局状态
class LBMSolver {
public:
    explicit LBMSolver(const SimConfig& cfg)
        : _cfg(cfg),
          _cyl{cfg.cyl_x, cfg.cyl_y, cfg.cyl_r},
          _mesh(cfg.nx, cfg.ny),
          _vel(_mesh, 2),
          _vel_next(_mesh, 2),
          _rho(_mesh, 1),
          _rho_next(_mesh, 1),
          _pie(_mesh, 3),
          _pie_next(_mesh, 3),
          _is_solid(_mesh, 1)
    {
        if (_cfg.tau() <= 0.5) {
            std::cerr << "[Warning] Tau (" << _cfg.tau() << ") <= 0.5, simulation will be unstable!\n";
        }
        init();
    }

    void run() {
        auto t_start = std::chrono::steady_clock::now();

        for (int step = 0; step < _cfg.max_steps; ++step) {
            // 1. 执行 Pull 模式迁移与碰撞
            pull_collide_and_force();

            // 2. 应用左右外边界条件
            apply_outer_boundaries();

            // 3. 交换矩与其缓冲区
            std::swap(_vel.data(), _vel_next.data());
            std::swap(_rho.data(), _rho_next.data());
            std::swap(_pie.data(), _pie_next.data());
        }

        auto t_end = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(t_end - t_start).count();
        std::cout << "cylinder reference finished: " << _cfg.max_steps
                  << " steps in " << elapsed << " s\n";
    }

    /// Dump rho, ux, uy (float64) for the comparison program.
    bool save_reference(const char* path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) {
            std::cerr << "cannot open " << path << "\n";
            return false;
        }

        const std::int32_t nx = _cfg.nx;
        const std::int32_t ny = _cfg.ny;
        out.write(reinterpret_cast<const char*>(&nx), sizeof(nx));
        out.write(reinterpret_cast<const char*>(&ny), sizeof(ny));

        std::vector<double> buf(static_cast<std::size_t>(_cfg.nx) * _cfg.ny);
        for (int y = 0; y < _cfg.ny; ++y)
            for (int x = 0; x < _cfg.nx; ++x)
                buf[static_cast<std::size_t>(y) * _cfg.nx + x] = _rho(x, y);
        out.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(buf.size() * sizeof(double)));

        for (int c = 0; c < 2; ++c) {
            for (int y = 0; y < _cfg.ny; ++y)
                for (int x = 0; x < _cfg.nx; ++x)
                    buf[static_cast<std::size_t>(y) * _cfg.nx + x] = _vel(x, y, c);
            out.write(reinterpret_cast<const char*>(buf.data()),
                      static_cast<std::streamsize>(buf.size() * sizeof(double)));
        }
        return static_cast<bool>(out);
    }

private:
    SimConfig _cfg;
    Circle _cyl;
    Mesh _mesh;
    Field<real_t> _vel;
    Field<real_t> _vel_next;
    Field<real_t> _rho;
    Field<real_t> _rho_next;
    Field<real_t> _pie;
    Field<real_t> _pie_next;
    Field<uint8_t> _is_solid;

    void init() {
        for (int y = 0; y < _cfg.ny; ++y) {
            for (int x = 0; x < _cfg.nx; ++x) {
                _rho(x, y) = _cfg.rho0;
                if (_cyl.contains(x, y)) {
                    _is_solid(x, y) = 1;
                    _vel(x, y, 0) = 0.0;
                    _vel(x, y, 1) = 0.0;
                } else {
                    _is_solid(x, y) = 0;
                    _vel(x, y, 0) = _cfg.u_in;
                    // 加入微小横向扰动以更快触发卡门涡街失稳
                    _vel(x, y, 1) = 1e-4 * std::sin(y * 0.1);
                }
            }
        }

        _vel_next = _vel;
        _rho_next = _rho;
        _pie_next = _pie;
    }

    inline real_t reconstruct_f_post(int x, int y, int i) const
    {
        auto r = _rho(x, y, 0);
        auto ux = _vel(x, y, 0);
        auto uy = _vel(x, y, 1);
        auto mxx = _pie(x, y, 0);
        auto mxy = _pie(x, y, 1);
        auto myy = _pie(x, y, 2);

        auto u2 = ux * ux + uy * uy;
        auto ciu = cx[i] * ux + cy[i] * uy;
        auto feq = weight[i] * r * (1.0 + 3.0 * ciu + 4.5 * ciu * ciu - 1.5 * u2);

        auto relax = 1.0 - _cfg.omega();
        auto mxx_post = relax * mxx;
        auto mxy_post = relax * mxy;
        auto myy_post = relax * myy;

        auto f_neq_post = feq +  4.5 * weight[i] * (mxx_post*(cx[i]*cx[i] - 1./3) + 2 * mxy_post * cx[i]*cy[i] + myy_post * (cy[i]*cy[i] - 1.0/3));

        return f_neq_post;
    }

    // Pull 模式核心循环：拉取上游碰撞后的分布函数 -> 处理半步反弹
    void pull_collide_and_force() {
        for (int y = 0; y < _cfg.ny; ++y) {
            for (int x = 1; x < _cfg.nx-1; ++x) {

                if (_is_solid(x, y)) continue;

                real_t sum_rho =0.0, sum_ux = 0.0, sum_uy = 0.0, sum_mxx = 0.0, sum_mxy= 0.0, sum_myy=0.0;

                for (int i = 0; i < NNeighbor; ++i) {
                    const Index src = _mesh.source_index(x, y, i);
                    real_t fi = 0.0;

                    // 越过左右外边界的分布函数由 apply_outer_boundaries 处理
                    if (!src.is_valid(_cfg.nx, _cfg.ny)) continue;

                    if (_is_solid(src.x, src.y)) {
                        // 半步反弹：上游是固体，因此拉取当前格点沿反方向 opp[i] 碰撞后的分布函数
                        fi = reconstruct_f_post(x, y, opp[i]);
                    } else {
                        // 正常流体迁移：从上游流体邻居拉取方向 i 碰撞后的分布函数
                        fi = reconstruct_f_post(src.x, src.y, i);
                    }

                    const auto ux = cx[i];
                    const auto uy = cy[i];
                    sum_rho += fi;
                    sum_ux += fi * ux;
                    sum_uy += fi * uy;
                    sum_mxx += fi * ux * ux;
                    sum_mxy += fi * ux * uy;
                    sum_myy += fi * uy * uy;
                }

                const auto nrho = sum_rho;
                const auto nux = sum_ux / sum_rho;
                const auto nuy = sum_uy / sum_rho;
                _rho_next(x, y, 0) = nrho;
                _vel_next(x, y, 0) = nux;
                _vel_next(x, y, 1) = nuy;
                _pie_next(x, y, 0) = sum_mxx - nrho * (1.0/3 + nux * nux);
                _pie_next(x, y, 1) = sum_mxy - nrho * (nux * nuy);
                _pie_next(x, y, 2) = sum_myy - nrho * (1.0/3 + nuy * nuy);
            }
        }
    }

    void apply_outer_boundaries() {
        for (int y = 0; y < _cfg.ny; ++y) {
            // 左边界：定速度入口（平衡态赋初值）
            _rho_next(0, y, 0) = _cfg.rho0;
            _vel_next(0, y, 0) = _cfg.u_in;
            _vel_next(0, y, 1) = 0.0;
            _pie_next(0, y, 0) = 0.0;
            _pie_next(0, y, 1) = 0.0;
            _pie_next(0, y, 2) = 0.0;

            // 右边界：零梯度自由出流
            auto const idr = _cfg.nx - 1;
            _rho_next(idr, y, 0) = _rho_next(idr-1, y, 0);
            _vel_next(idr, y, 0) = _vel_next(idr-1, y, 0);
            _vel_next(idr, y, 1) = _vel_next(idr-1, y, 1);
            _pie_next(idr, y, 0) = _pie_next(idr-1, y, 0);
            _pie_next(idr, y, 1) = _pie_next(idr-1, y, 1);
            _pie_next(idr, y, 2) = _pie_next(idr-1, y, 2);
        }
    }
};

int main(int argc, char* argv[]) {
    SimConfig config;
    LBMSolver solver(config);
    solver.run();

    const char* path = (argc > 1) ? argv[1] : "cylinder_reference.bin";
    if (!solver.save_reference(path))
        return 1;
    std::cout << "reference written to " << path << "\n";
    return 0;
}
