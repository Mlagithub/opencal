#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/pdf/gpu_halo_codec.hpp>
#include <OpenCAL/pipeline/pdf/halo_pack_cpu.hpp>
#include <OpenCAL/pipeline/pdf/mpi_halo_exchange.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <paramweave/parameter.h>

#include "../convergence_builder.hpp"
#include "pdf_builder_internal.hpp"

namespace opencal
{
    // ═══ 12. Convergence ═══

    void compile_pdf_convergence(CompileContext &ctx, pipeline::Observation &observations)
    {
        // 收敛判据覆盖本 rank 的全部块：每块一份宏观入口，节点表回填为本块的
        // 流体节点。只取第一块会漏掉其他块的贡献；用整块视图（含 halo 与固壁）
        // 会让同一格子随分解被重复统计，残差随分解方式漂移。
        if (std::holds_alternative<std::monostate>(ctx.spec.convergence.config))
            return;

        // 监控与观测器共用同一个服务对象；PDF 的视图缓存前提因此只有一处。
        auto &services = pipeline::ensure_observation_services(ctx.sim);
        auto samples = observers::make_sample_targets(ctx.sim, services);
        observers::SamplingView().fill_fluid_nodes(samples);
        pipeline::compile_convergence(ctx.spec, ctx.root, ctx.sim, std::move(samples),
                                      ctx.output_dir, observations);
    }

    // ═══ 13. MPI Halo exchange ═══

    void compile_pdf_mpi_halo(CompileContext &ctx, scheme::PdfScheme &pdf)
    {
#ifdef OPENCAL_ENABLE_MPI
        if (ctx.use_mpi && !ctx.local_domain.blocks.empty())
        {
            auto transport = communication::create_transport(ctx.local_domain.blocks);
            const std::string pack_mode =
                paramweave::get_or_default<paramweave::ExecutionCommunicationPdfmodeKey>(ctx.root);

            std::unique_ptr<pipeline::pdf::IHaloPackStrategy> pack_strat;
#ifdef OPENCAL_ENABLE_CUDA
            // GPU 后端里分布函数只在设备上推进，宿主副本要等观测才 D2H 下来；用宿主
            // codec 打包会把上一步的副本发出去。这里换成绑到设备指针的 codec：打包
            // 在设备上做，宿主缓冲只做 MPI 的传输载体。
            if (ctx.spec.backend == BackendKind::Cuda && !ctx.gpu_halo_bindings.empty())
            {
                ASSERT_ENSURE(pack_mode == "FullPdf", ConfigValidationFailed,
                              "Execution.Communication.PdfMode",
                              "the Cuda backend exchanges distribution functions; "
                              "PdfMode must be FullPdf");
                pack_strat =
                    std::make_unique<pipeline::pdf::GpuHaloPackStrategy>(ctx.gpu_halo_bindings);
            }
            else
#endif
            {
                pack_strat = pipeline::pdf::create_pack_strategy(pack_mode);
            }

            auto halo_xchg = std::make_shared<pipeline::pdf::MpiHaloExchange>();
            halo_xchg->init(std::move(ctx.local_domain), ctx.sim, std::move(transport),
                            std::move(pack_strat));

            pdf.set_halo_exchange([halo_xchg](int p) { halo_xchg->begin(p); },
                                  [halo_xchg]() { halo_xchg->end(); });
            OPENCAL_INFO_ALL("MPI: halo exchange registered (",
                             halo_xchg->uses_device_transfer() ? "device-direct" : "host-staging",
                             ")");
        }
#endif
    }

    // ═══ 14. Diagnostic dashboard ═══

    void compile_pdf_diagnostics(const CompileContext &ctx)
    {
        auto &s = ctx.spec;

        OPENCAL_INFO("── Diagnostic Dashboard ──");
        OPENCAL_INFO("  Global grid: ", static_cast<long long>(ctx.global_domain.Nx), " × ",
                     static_cast<long long>(ctx.global_domain.Ny), " × ",
                     static_cast<long long>(ctx.global_domain.Nz));
        OPENCAL_INFO("  Dx = ", s.grid.dx[0]);
        for (const auto &blk : ctx.sim.blocks)
        {
            OPENCAL_INFO("  Block ", static_cast<long long>(blk.block_id()), ": ",
                         static_cast<long long>(blk.nx), " × ", static_cast<long long>(blk.ny),
                         " × ", static_cast<long long>(blk.nz),
                         "  nodes=", static_cast<long long>(blk.num_nodes()),
                         "  distributions=", static_cast<int>(blk.distributions.size()));
            for (const auto &d : blk.distributions)
            {
                OPENCAL_INFO("    [", d.name, "] ", lattice_name(d.lattice_tag),
                             " macro=", d.has_macro_fields, " force=", d.has_force_field,
                             " tau=", d.tau, " omega=", d.omega());
            }
        }
        OPENCAL_INFO("──────────────────────────────");
    }

} // namespace opencal
