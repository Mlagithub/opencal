#pragma once

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <cstddef>
#include <vector>

namespace opencal::pipeline::moment
{

    /**
     * @brief Halo payload of the moment representation.
     *
     * A ghost node needs the density, velocity, the relaxed Pi produced by the
     * collide stage, and the relaxation rate actually used at that node. Sending
     * the relaxed Pi rather than raw moments lets the receiver gather exactly the
     * value the post-collision state would have.
     */
    template <typename Lattice = core::lattice::D2Q9, class MacroT = core::real_t,
              class PiT = core::real_t, class SgsModel = opencal::dynamics::relaxation::NoSgs>
    class MomentHaloPack
    {
      public:
        static constexpr int dim = Lattice::D;
        using layout = opencal::representation::moment::MomentLayout<dim>;
        using view_t = opencal::representation::moment::MomentView<dim, MacroT, PiT>;
        using kernel_t =
            opencal::dynamics::relaxation::MomentRelaxationKernel<Lattice, MacroT, PiT, SgsModel>;
        using index_t = core::Index;

        static constexpr std::size_t payload_size =
            1u + static_cast<std::size_t>(dim) + layout::n_pi + 1u;

        /// 把节点负载写入一段已分配好的连续缓冲（不改变其长度）。
        static void pack(const view_t &current, const kernel_t &kernel,
                         core::span<const index_t> nodes, core::span<core::real_t> buffer)
        {
            ASSERT_ENSURE(buffer.size() >= nodes.size() * payload_size, InvalidArgument,
                          "MomentHaloPack",
                          "halo pack buffer is smaller than the requested payload");
            std::size_t p = 0;
            for (const index_t n : nodes)
            {
                buffer[p++] = current.rho(n);
                for (int d = 0; d < dim; ++d)
                {
                    buffer[p++] = kernel.halo_velocity(current, n, d);
                }
                for (int c = 0; c < layout::n_pi; ++c)
                {
                    buffer[p++] = kernel.post_pi(n, c);
                }
                buffer[p++] = kernel.effective_omega(n);
            }
        }

        static void pack(const view_t &current, const kernel_t &kernel,
                         core::span<const index_t> nodes, std::vector<core::real_t> &buffer)
        {
            buffer.resize(nodes.size() * payload_size);
            pack(current, kernel, nodes, core::span<core::real_t>(buffer.data(), buffer.size()));
        }

        static void unpack(view_t &current, kernel_t &kernel, core::span<const index_t> nodes,
                           core::span<const core::real_t> buffer)
        {
            ASSERT_ENSURE(buffer.size() >= nodes.size() * payload_size, InvalidArgument,
                          "MomentHaloPack",
                          "halo unpack buffer is smaller than the requested payload");
            std::size_t p = 0;
            for (const index_t n : nodes)
            {
                current.set_rho(n, buffer[p++]);
                for (int d = 0; d < dim; ++d)
                {
                    current.set_u(n, d, buffer[p++]);
                }
                for (int c = 0; c < layout::n_pi; ++c)
                {
                    kernel.set_post_pi(n, c, buffer[p++]);
                }
                kernel.set_effective_omega(n, buffer[p++]);
            }
        }

        static void unpack(view_t &current, kernel_t &kernel, core::span<const index_t> nodes,
                           const std::vector<core::real_t> &buffer)
        {
            unpack(current, kernel, nodes,
                   core::span<const core::real_t>(buffer.data(), buffer.size()));
        }
    };

} // namespace opencal::pipeline::moment
