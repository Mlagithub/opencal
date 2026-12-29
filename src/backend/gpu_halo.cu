// ============================================================================
//  gpu_halo.cu — GPU halo pack / unpack kernels and their launch wrappers
// ============================================================================
//
//  内核只做“按面节点列表把 Q 个值搬进/搬出连续缓冲”，通信本身在宿主侧走
//  MPI。wrapper 用格子标签手动分派，因为这个文件不能引入宿主配置层头文件。

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/communication/halo_pack.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/lattice_slot.hpp>
#include <OpenCAL/core/run_status.hpp>

#include <cuda_runtime.h>

#include <string>

namespace opencal::communication
{

    namespace
    {
        constexpr int kThreads = 256;

        /// A halo kernel that failed to launch leaves the exchange buffer
        /// untouched; report it as a device failure instead of letting the
        /// step continue on stale halo data.
        void check_halo_launch(cudaError_t status, const char *what)
        {
            if (status != cudaSuccess)
                throw DeviceError(std::string("gpu halo: ") + what + ": " +
                                  cudaGetErrorString(status));
        }
    } // namespace

    // ============================================================================
    //  launch_pack_halo_kernel
    // ============================================================================

    template <typename Lattice>
    __global__ void launch_pack_halo_kernel(const core::Index *d_send_map, core::Index N_face,
                                            const core::real_t *d_pdfs, core::real_t *d_send_buf,
                                            core::Index N_total, int Q, int parity)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= static_cast<int>(N_face))
            return;

        core::Index local_idx = d_send_map[idx];
        int n = static_cast<int>(N_face);
        for (int q = 0; q < Q; ++q)
        {
            const int slot = core::pdf_slot<Lattice>(q, parity);
            d_send_buf[q * n + idx] =
                d_pdfs[static_cast<std::size_t>(slot) * static_cast<std::size_t>(N_total) +
                       static_cast<std::size_t>(local_idx)];
        }
    }

    // ============================================================================
    //  launch_unpack_halo_kernel
    // ============================================================================

    template <typename Lattice>
    __global__ void launch_unpack_halo_kernel(const core::Index *d_recv_map, core::Index N_face,
                                              const core::real_t *d_recv_buf, core::real_t *d_pdfs,
                                              core::real_t *d_macro, core::Index N_total, int Q,
                                              int parity)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= static_cast<int>(N_face))
            return;

        core::Index local_idx = d_recv_map[idx];
        int n = static_cast<int>(N_face);
        int total = static_cast<int>(N_total);

        core::real_t rho = core::real_t(0);
        core::real_t u[3] = {core::real_t(0), core::real_t(0), core::real_t(0)};

        for (int q = 0; q < Q; ++q)
        {
            const core::real_t fq = d_recv_buf[q * n + idx];
            const int slot = core::pdf_slot<Lattice>(q, parity);
            d_pdfs[static_cast<std::size_t>(slot) * static_cast<std::size_t>(total) +
                   static_cast<std::size_t>(local_idx)] = fq;
            rho += fq;
            for (int d = 0; d < Lattice::D; ++d)
                u[d] += fq * static_cast<core::real_t>(Lattice::c_at(q, d));
        }

        if (d_macro == nullptr)
            return;

        // 与宿主 codec 逐项同义：rho=Σf，u=Σf·c/rho；rho 非正说明收到的数据已经
        // 不可用，速度置零而不是产生 inf。
        d_macro[0 * total + static_cast<int>(local_idx)] = rho;
        const core::real_t inv_rho =
            (rho > core::real_t(0)) ? (core::real_t(1) / rho) : core::real_t(0);
        for (int d = 0; d < Lattice::D; ++d)
            d_macro[(d + 1) * total + static_cast<int>(local_idx)] = u[d] * inv_rho;
    }

    // ── Explicit instantiations ────────────────────────────────────────────────

    template __global__ void launch_pack_halo_kernel<core::lattice::D2Q9>(const core::Index *,
                                                                          core::Index,
                                                                          const core::real_t *,
                                                                          core::real_t *,
                                                                          core::Index, int, int);
    template __global__ void launch_unpack_halo_kernel<core::lattice::D2Q9>(
        const core::Index *, core::Index, const core::real_t *, core::real_t *, core::real_t *,
        core::Index, int, int);

    template __global__ void launch_pack_halo_kernel<core::lattice::D3Q19>(const core::Index *,
                                                                           core::Index,
                                                                           const core::real_t *,
                                                                           core::real_t *,
                                                                           core::Index, int, int);
    template __global__ void launch_unpack_halo_kernel<core::lattice::D3Q19>(
        const core::Index *, core::Index, const core::real_t *, core::real_t *, core::real_t *,
        core::Index, int, int);

    template __global__ void launch_pack_halo_kernel<core::lattice::D3Q27>(const core::Index *,
                                                                           core::Index,
                                                                           const core::real_t *,
                                                                           core::real_t *,
                                                                           core::Index, int, int);
    template __global__ void launch_unpack_halo_kernel<core::lattice::D3Q27>(
        const core::Index *, core::Index, const core::real_t *, core::real_t *, core::real_t *,
        core::Index, int, int);

    // ============================================================================
    //  Host-callable wrappers
    // ============================================================================

    bool has_halo_kernel(LatticeTag tag)
    {
        return tag == LatticeTag::D2Q9 || tag == LatticeTag::D3Q19 || tag == LatticeTag::D3Q27;
    }

    void launch_halo_pack(LatticeTag tag, const core::Index *d_nodes, core::Index n,
                          const core::real_t *d_pdfs, core::real_t *d_send, core::Index n_total,
                          int q, int parity, cudaStream_t stream)
    {
        const int blocks = (static_cast<int>(n) + kThreads - 1) / kThreads;
        switch (tag)
        {
        case LatticeTag::D2Q9:
            launch_pack_halo_kernel<core::lattice::D2Q9>
                <<<blocks, kThreads, 0, stream>>>(d_nodes, n, d_pdfs, d_send, n_total, q, parity);
            break;
        case LatticeTag::D3Q19:
            launch_pack_halo_kernel<core::lattice::D3Q19>
                <<<blocks, kThreads, 0, stream>>>(d_nodes, n, d_pdfs, d_send, n_total, q, parity);
            break;
        case LatticeTag::D3Q27:
            launch_pack_halo_kernel<core::lattice::D3Q27>
                <<<blocks, kThreads, 0, stream>>>(d_nodes, n, d_pdfs, d_send, n_total, q, parity);
            break;
        default:
            return;
        }
        check_halo_launch(cudaGetLastError(), "halo pack launch");
    }

    void launch_halo_unpack(LatticeTag tag, const core::Index *d_nodes, core::Index n,
                            const core::real_t *d_recv, core::real_t *d_pdfs, core::real_t *d_macro,
                            core::Index n_total, int q, int parity, cudaStream_t stream)
    {
        const int blocks = (static_cast<int>(n) + kThreads - 1) / kThreads;
        switch (tag)
        {
        case LatticeTag::D2Q9:
            launch_unpack_halo_kernel<core::lattice::D2Q9><<<blocks, kThreads, 0, stream>>>(
                d_nodes, n, d_recv, d_pdfs, d_macro, n_total, q, parity);
            break;
        case LatticeTag::D3Q19:
            launch_unpack_halo_kernel<core::lattice::D3Q19><<<blocks, kThreads, 0, stream>>>(
                d_nodes, n, d_recv, d_pdfs, d_macro, n_total, q, parity);
            break;
        case LatticeTag::D3Q27:
            launch_unpack_halo_kernel<core::lattice::D3Q27><<<blocks, kThreads, 0, stream>>>(
                d_nodes, n, d_recv, d_pdfs, d_macro, n_total, q, parity);
            break;
        default:
            return;
        }
        check_halo_launch(cudaGetLastError(), "halo unpack launch");
    }

} // namespace opencal::communication

#endif // OPENCAL_ENABLE_CUDA
