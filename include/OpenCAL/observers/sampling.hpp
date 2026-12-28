#pragma once
// ============================================================================
//  sampling.hpp — moment-side sampling helpers for observers
// ============================================================================
//
//  The moment engine exposes a `current_view()` with rho/u accessors.  These
//  helpers turn that view into the same quantities the distribution observers
//  report (kinetic energy, shell-averaged spectrum) without depending on a
//  concrete lattice or storage.

#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <ostream>
#include <vector>

namespace opencal::observers::moment
{

    namespace detail
    {

        constexpr double kPi = 3.14159265358979323846;

        /// In-place radix-2 Cooley-Tukey FFT.  The transform is unnormalised; the
        /// spectrum below divides by the grid volume squared to stay consistent with
        /// the physical kinetic energy.
        inline void fft_inplace(std::vector<std::complex<double>> &a, bool inverse)
        {
            const std::size_t n = a.size();
            for (std::size_t i = 1, j = 0; i < n; ++i)
            {
                std::size_t bit = n >> 1;
                for (; j & bit; bit >>= 1)
                    j ^= bit;
                j ^= bit;
                if (i < j)
                    std::swap(a[i], a[j]);
            }

            for (std::size_t len = 2; len <= n; len <<= 1)
            {
                const double ang = 2.0 * kPi / static_cast<double>(len) * (inverse ? 1.0 : -1.0);
                const std::complex<double> wlen(std::cos(ang), std::sin(ang));
                for (std::size_t i = 0; i < n; i += len)
                {
                    std::complex<double> w(1.0, 0.0);
                    for (std::size_t j = 0; j < len / 2; ++j)
                    {
                        const auto u = a[i + j];
                        const auto v = a[i + j + len / 2] * w;
                        a[i + j] = u + v;
                        a[i + j + len / 2] = u - v;
                        w *= wlen;
                    }
                }
            }
        }

        inline void fft3(std::vector<std::complex<double>> &field, core::Index nx, core::Index ny,
                         core::Index nz)
        {
            std::vector<std::complex<double>> line;

            const auto flat = [nx, ny](core::Index x, core::Index y, core::Index z)
            {
                return core::lattice_flat_index(core::LatticeIndex{static_cast<int>(x),
                                                                   static_cast<int>(y),
                                                                   static_cast<int>(z)},
                                                static_cast<int>(nx), static_cast<int>(ny));
            };

            line.resize(nx);
            for (core::Index z = 0; z < nz; ++z)
                for (core::Index y = 0; y < ny; ++y)
                {
                    for (core::Index x = 0; x < nx; ++x)
                        line[x] = field[flat(x, y, z)];
                    fft_inplace(line, false);
                    for (core::Index x = 0; x < nx; ++x)
                        field[flat(x, y, z)] = line[x];
                }

            line.resize(ny);
            for (core::Index z = 0; z < nz; ++z)
                for (core::Index x = 0; x < nx; ++x)
                {
                    for (core::Index y = 0; y < ny; ++y)
                        line[y] = field[flat(x, y, z)];
                    fft_inplace(line, false);
                    for (core::Index y = 0; y < ny; ++y)
                        field[flat(x, y, z)] = line[y];
                }

            if (nz > 1)
            {
                line.resize(nz);
                for (core::Index y = 0; y < ny; ++y)
                    for (core::Index x = 0; x < nx; ++x)
                    {
                        for (core::Index z = 0; z < nz; ++z)
                            line[z] = field[flat(x, y, z)];
                        fft_inplace(line, false);
                        for (core::Index z = 0; z < nz; ++z)
                            field[flat(x, y, z)] = line[z];
                    }
            }
        }

    } // namespace detail

    /// Highest shell index that the spectrum can populate for this grid.
    inline int spectrum_shell_max(core::Index nx, core::Index ny, core::Index nz)
    {
        return static_cast<int>(
            std::ceil(std::sqrt(3.0) * 0.5 * static_cast<double>(std::max(nx, std::max(ny, nz)))));
    }

    /// Fold one transformed velocity component into the shell energy bins.
    inline void accumulate_spectrum_shell(const std::vector<std::complex<double>> &field,
                                          core::Index nx, core::Index ny, core::Index nz,
                                          std::vector<double> &shell)
    {
        const double volume = static_cast<double>(nx * ny * nz);
        for (core::Index z = 0; z < nz; ++z)
        {
            const int kz = (nz == 1) ? 0
                                     : (z <= nz / 2 ? static_cast<int>(z)
                                                    : static_cast<int>(z) - static_cast<int>(nz));
            for (core::Index y = 0; y < ny; ++y)
            {
                const int ky = (y <= ny / 2 ? static_cast<int>(y)
                                            : static_cast<int>(y) - static_cast<int>(ny));
                for (core::Index x = 0; x < nx; ++x)
                {
                    const int kx = (x <= nx / 2 ? static_cast<int>(x)
                                                : static_cast<int>(x) - static_cast<int>(nx));
                    const double r = std::sqrt(static_cast<double>(kx * kx + ky * ky + kz * kz));
                    const int k = static_cast<int>(r + 0.5);
                    const auto &value = field[core::lattice_flat_index(
                        core::LatticeIndex{static_cast<int>(x), static_cast<int>(y),
                                           static_cast<int>(z)},
                        static_cast<int>(nx), static_cast<int>(ny))];
                    shell[static_cast<std::size_t>(k)] +=
                        0.5 * std::norm(value) / (volume * volume);
                }
            }
        }
    }

    /// Emit one spectrum block from already accumulated shell energies.
    inline void write_spectrum_shells(core::Index step, int shell_max,
                                      const std::vector<double> &shell, std::ostream &out)
    {
        for (int k = 0; k <= shell_max; ++k)
            out << step << ',' << k << ',' << shell[static_cast<std::size_t>(k)] << '\n';
    }

    /// Shell-averaged kinetic energy spectrum, sum_k E(k) = total energy / volume.
    ///
    /// 输入是已经拷出的速度分量（节点交错），因此可以在后台线程执行：任务不
    /// 持有任何模拟视图，也不会读到下一步的数据。
    inline void write_spectrum(const std::vector<core::real_t> &velocity, core::Index nx,
                               core::Index ny, core::Index nz, int dim, core::Index step,
                               std::ostream &out)
    {
        const core::Index nodes = nx * ny * nz;
        const int kmax = spectrum_shell_max(nx, ny, nz);
        std::vector<double> shell(static_cast<std::size_t>(kmax) + 2, 0.0);

        for (int d = 0; d < dim; ++d)
        {
            std::vector<std::complex<double>> field(static_cast<std::size_t>(nodes));
            for (core::Index i = 0; i < nodes; ++i)
                field[static_cast<std::size_t>(i)] =
                    velocity[static_cast<std::size_t>(i) * static_cast<std::size_t>(dim) +
                             static_cast<std::size_t>(d)];

            detail::fft3(field, nx, ny, nz);
            accumulate_spectrum_shell(field, nx, ny, nz, shell);
        }

        write_spectrum_shells(step, kmax, shell, out);
    }

    /// Convenience overload for a live view: copies the components out and reuses
    /// the staged implementation, so both paths share one numeric definition.
    template <class View>
    void write_spectrum(const View &view, core::Index nx, core::Index ny, core::Index nz, int dim,
                        core::Index step, std::ostream &out)
    {
        const core::Index nodes = nx * ny * nz;
        std::vector<core::real_t> velocity(static_cast<std::size_t>(nodes) *
                                           static_cast<std::size_t>(dim));
        for (core::Index i = 0; i < nodes; ++i)
            for (int d = 0; d < dim; ++d)
                velocity[static_cast<std::size_t>(i) * static_cast<std::size_t>(dim) +
                         static_cast<std::size_t>(d)] = view.u(i, d);
        write_spectrum(velocity, nx, ny, nz, dim, step, out);
    }

    /// Total kinetic energy of the committed moment layer.
    template <class Simulation>
    double kinetic_energy(Simulation &simulation, core::Index nodes, int dim)
    {
        auto view = simulation.current_view();
        double ek = 0.0;
        for (core::Index i = 0; i < nodes; ++i)
        {
            double u2 = 0.0;
            for (int d = 0; d < dim; ++d)
                u2 += view.u(i, d) * view.u(i, d);
            ek += 0.5 * view.rho(i) * u2;
        }
        return ek;
    }

    /// 从已物化的宏观快照求总动能。
    ///
    /// 快照里的速度是含半力修正的物理速度，与观察器看到的宏观场一致；直接读
    /// 引擎当前视图拿到的是动量速度，外力非零时会系统性偏低。
    inline double kinetic_energy(const domain::MacroFieldView &view, int dim)
    {
        const core::Index nodes = view.num_nodes();
        double ek = 0.0;
        for (core::Index i = 0; i < nodes; ++i)
        {
            double u2 = 0.0;
            for (int d = 0; d < dim; ++d)
            {
                const double u = static_cast<double>(view.u(i, d));
                u2 += u * u;
            }
            ek += 0.5 * static_cast<double>(view.rho(i)) * u2;
        }
        return ek;
    }

} // namespace opencal::observers::moment
