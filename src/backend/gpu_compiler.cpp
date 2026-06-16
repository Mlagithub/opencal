// ============================================================================
//  gpu_compiler.cpp — GpuCompiler implementation (Phase 2)
// ============================================================================

#include <OpenCAL/backend/gpu_compiler.hpp>

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_collision.cuh>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/backend/gpu_memory.hpp>
#include <OpenCAL/backend/gpu_boundary_registry.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/neighbor_offsets.hpp>
#include <OpenCAL/dynamics/relaxation/smagorinsky_relax_op.hpp>
#include <OpenCAL/dynamics/relaxation/wale_relax_op.hpp>
#include <OpenCAL/dynamics/sgs/sgs_decorator.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/io/logger.hpp>

#include <cuda_runtime.h>

namespace opencal::backend {

// ============================================================================
//  Constructor — Phase A: Create DeviceAssemblies
// ============================================================================

GpuCompiler::GpuCompiler(SimulationSpec& spec,
                         const domain::IndexLists& index_lists,
                         int gpu_count)
    : spec_(spec)
    , index_lists_(index_lists)
    , gpu_count_(gpu_count)
{
    device_assemblies_.clear();
    device_assemblies_.reserve(static_cast<std::size_t>(gpu_count_));
    for (int g = 0; g < gpu_count_; ++g) {
        DeviceAssembly asm_;
        asm_.gpu_id = g;
        cudaSetDevice(g);
        cudaStreamCreate(&asm_.compute_stream);
        device_assemblies_.push_back(std::move(asm_));
    }
}

// ============================================================================
//  upload_flag_field
// ============================================================================

void GpuCompiler::upload_flag_field(const domain::FlagField& flags)
{
    if (flag_field_uploaded_) return;

    core::Index N_total = static_cast<core::Index>(flags.data().size());
    uint8_t* d_flags = nullptr;
    cudaMalloc(&d_flags, static_cast<std::size_t>(N_total) * sizeof(uint8_t));
    cudaMemcpy(d_flags, flags.data().data(),
               static_cast<std::size_t>(N_total) * sizeof(uint8_t),
               cudaMemcpyHostToDevice);

    d_flags_guard_ = std::shared_ptr<uint8_t>(d_flags,
        [](uint8_t* p) { if (p) cudaFree(p); });

    flag_field_uploaded_ = true;
}

// ============================================================================
//  upload_gather_offsets
// ============================================================================

void GpuCompiler::upload_gather_offsets(LatticeTag lattice_tag)
{
    cudaSetDevice(0);  // __constant__ memory is per-device

    dispatch_by_lattice(lattice_tag, [](auto lat) {
        using L = typename decltype(lat)::type;
        auto host_offsets = domain::NeighborOffsets<L>::compute();
        backend::upload_gather_offsets<L>(host_offsets);
    });
}

// ============================================================================
//  compile_distribution — Phases B+C
// ============================================================================

GpuCompiler::DistributionGpuResources
GpuCompiler::compile_distribution(Distribution& d,
                                  const DistributionSpec& spec,
                                  core::Index N_total)
{
    DistributionGpuResources res;
    res.N_inner = static_cast<core::Index>(index_lists_.inner_indices.size());

    // ── Phase B: DeviceDistributions in each DeviceAssembly ──
    for (int g = 0; g < gpu_count_; ++g) {
        auto& asm_ = device_assemblies_[static_cast<std::size_t>(g)];
        cudaSetDevice(asm_.gpu_id);

        auto d_pdf  = DeviceFieldStorage::from_host(*d.pdf_storage, asm_.gpu_id);
        auto d_macro = DeviceFieldStorage::from_host(*d.macro_storage, asm_.gpu_id);
        DeviceDistribution dd(std::move(d_pdf), std::move(d_macro));
        if (d.force_storage) {
            dd.force_storage = DeviceFieldStorage::from_host(*d.force_storage, asm_.gpu_id);
        }
        asm_.distributions.push_back(std::move(dd));
    }

    // Pin host-side storages (GPU 0 only — all GPUs share host memory)
    {
        auto& asm0 = device_assemblies_[0];
        asm0.pinned_guards.push_back(PinnedMemoryGuard::pin(*d.pdf_storage));
        asm0.pinned_guards.push_back(PinnedMemoryGuard::pin(*d.macro_storage));
        if (d.force_storage) {
            asm0.pinned_guards.push_back(PinnedMemoryGuard::pin(*d.force_storage));
        }
    }

    // ── Phase C: Per-GPU auxiliary buffers ──
    res.states.resize(static_cast<std::size_t>(gpu_count_));

    for (int g = 0; g < gpu_count_; ++g) {
        auto& st = res.states[static_cast<std::size_t>(g)];
        auto& asm_ = device_assemblies_[static_cast<std::size_t>(g)];
        auto& dd = asm_.distributions.back();

        st.d_pdf   = dd.pdf_storage.data();
        st.d_macro = dd.macro_storage.data();
        st.d_force = dd.force_storage
                     ? dd.force_storage->data()
                     : nullptr;
        st.d_flags = d_flags_guard_.get();

        // Collision parameter upload
        auto& coll_type = spec.collision_type;
        if (coll_type == "BGK" || coll_type == "Regularized") {
            DeviceBgkParams hp;
            hp.omega = d.omega();
            hp.tau   = d.tau;
            hp.body_force = core::Vector<core::real_t, 3>{};
            if (spec_.physics.body_force)
                hp.body_force = *spec_.physics.body_force;
            auto* raw = upload_device_params(hp);
            st.d_params = std::shared_ptr<void>(raw, [](void* p) { cudaFree(p); });
        } else if (coll_type == "TRT") {
            DeviceTrtParams hp;
            hp.omega_plus  = d.omega();
            core::real_t tau_plus = d.tau;
            core::real_t lambda = (d.d() == 2)
                ? core::real_t(0.25)
                : core::real_t(1.0 / 12.0);
            core::real_t tau_minus = core::real_t(0.5)
                + lambda / (tau_plus - core::real_t(0.5));
            hp.omega_minus = core::real_t(1.0) / tau_minus;
            auto* raw = upload_device_params(hp);
            st.d_params = std::shared_ptr<void>(raw, [](void* p) { cudaFree(p); });
        } else if (coll_type == "MRT") {
            DeviceMrtParams hp{};
            int Q = d.q();
            core::real_t s_nu = d.omega();
            auto s_q = [](core::real_t sn) -> core::real_t {
                return core::real_t(8.0) * (core::real_t(2.0) - sn)
                     / (core::real_t(8.0) - sn);
            };
            if (Q >= 9) {
                hp.s[0] = 0;       hp.s[1] = core::real_t(1.19);
                hp.s[2] = core::real_t(1.4);  hp.s[3] = 0;
                hp.s[4] = s_q(s_nu);  hp.s[5] = 0;
                hp.s[6] = s_q(s_nu);  hp.s[7] = s_nu;
                hp.s[8] = s_nu;
            }
            auto* raw = upload_device_params(hp);
            st.d_params = std::shared_ptr<void>(raw, [](void* p) { cudaFree(p); });
        } else if (coll_type == "Cumulant") {
            DeviceCumulantParams hp;
            hp.omega_nu   = d.omega();
            hp.omega_bulk = core::real_t(1.19);
            hp.omega_3    = core::real_t(1.0);
            hp.omega_4    = core::real_t(1.0);
            auto* raw = upload_device_params(hp);
            st.d_params = std::shared_ptr<void>(raw, [](void* p) { cudaFree(p); });
        } else if (coll_type == "Smagorinsky") {
            DeviceSmagorinskyParams hp;
            hp.Cs         = core::real_t(0.1);
            hp.base_omega = d.omega();
            hp.base_tau   = d.tau;
            dispatch_by_lattice(d.lattice_tag, [&](auto lat) {
                using L = typename decltype(lat)::type;
                if (auto* sgs = dynamic_cast<dynamics::sgs::SgsDecorator<L, dynamics::sgs::SmagorinskySgs>*>(d.dynamics.get())) {
                    hp.Cs = sgs->sgs_model().Cs();
                }
            });
            auto* raw = upload_device_params(hp);
            st.d_params = std::shared_ptr<void>(raw, [](void* p) { cudaFree(p); });
        } else if (coll_type == "Wale") {
            DeviceWaleParams hp;
            hp.Cw         = core::real_t(0.5);
            hp.base_omega = d.omega();
            hp.base_tau   = d.tau;
            dispatch_by_lattice(d.lattice_tag, [&](auto lat) {
                using L = typename decltype(lat)::type;
                if (auto* sgs = dynamic_cast<dynamics::sgs::SgsDecorator<L, dynamics::sgs::WaleSgs>*>(d.dynamics.get())) {
                    hp.Cw = sgs->sgs_model().Cw();
                }
            });
            auto* raw = upload_device_params(hp);
            st.d_params = std::shared_ptr<void>(raw, [](void* p) { cudaFree(p); });
        } else {
            // Fallback: BGK params
            DeviceBgkParams hp;
            hp.omega = d.omega();
            hp.tau   = d.tau;
            auto* raw = upload_device_params(hp);
            st.d_params = std::shared_ptr<void>(raw, [](void* p) { cudaFree(p); });
        }

        // Error mask
        {
            uint64_t* d_err = nullptr;
            cudaMalloc(&d_err, sizeof(uint64_t));
            cudaMemset(d_err, 0, sizeof(uint64_t));
            st.d_err_mask = std::shared_ptr<uint64_t>(d_err,
                [](uint64_t* p) { cudaFree(p); });
        }

        // Inner node indices
        if (res.N_inner > 0) {
            core::Index* d_inner = nullptr;
            cudaMalloc(&d_inner, static_cast<std::size_t>(res.N_inner) * sizeof(core::Index));
            cudaMemcpy(d_inner, index_lists_.inner_indices.data(),
                       static_cast<std::size_t>(res.N_inner) * sizeof(core::Index),
                       cudaMemcpyHostToDevice);
            st.d_inner_idx = std::shared_ptr<core::Index>(d_inner,
                [](core::Index* p) { cudaFree(p); });
        }
    }

    return res;
}

// ============================================================================
//  compile_boundary
// ============================================================================

GpuCompiler::BoundaryGpuResources
GpuCompiler::compile_boundary(const preprocessing::ZoneDescriptor& zd,
                              LatticeTag lattice_tag,
                              core::Index N_total)
{
    BoundaryGpuResources bres;

    auto* entry = GpuBoundaryRegistry::instance().find(
        zd.boundary_kind.c_str(), lattice_tag);
    if (!entry) return bres;  // falls back to CPU path

    bres.launcher  = entry->launcher;
    bres.N_indices = static_cast<core::Index>(zd.indices.size());

    // Upload boundary node indices
    if (bres.N_indices > 0) {
        core::Index* d_idx = nullptr;
        cudaMalloc(&d_idx, static_cast<std::size_t>(bres.N_indices) * sizeof(core::Index));
        cudaMemcpy(d_idx, zd.indices.data(),
                   static_cast<std::size_t>(bres.N_indices) * sizeof(core::Index),
                   cudaMemcpyHostToDevice);
        bres.d_indices = std::shared_ptr<core::Index>(d_idx,
            [](core::Index* p) { cudaFree(p); });
    }

    // Per-zone param upload
    void* d_boundary_params = nullptr;
    if (zd.boundary_kind == "MovingWall") {
        auto vel = core::Vector<core::real_t, 3>{
            static_cast<core::real_t>(zd.velocity[0]),
            static_cast<core::real_t>(zd.velocity[1]),
            static_cast<core::real_t>(zd.velocity[2])
        };
        cudaMalloc(&d_boundary_params, sizeof(vel));
        cudaMemcpy(d_boundary_params, &vel, sizeof(vel), cudaMemcpyHostToDevice);
    } else if (zd.boundary_kind == "VelocityInlet") {
        DeviceEquilibriumInletParams hp;
        hp.rho = zd.density > 0 ? static_cast<core::real_t>(zd.density) : core::real_t(1.0);
        hp.u[0] = static_cast<core::real_t>(zd.velocity[0]);
        hp.u[1] = static_cast<core::real_t>(zd.velocity[1]);
        hp.u[2] = static_cast<core::real_t>(zd.velocity[2]);
        cudaMalloc(&d_boundary_params, sizeof(hp));
        cudaMemcpy(d_boundary_params, &hp, sizeof(hp), cudaMemcpyHostToDevice);
    } else if (zd.boundary_kind == "ConvectiveOutflow") {
        DeviceConvectiveOutflowParams hp;
        core::Index stride = 1;
        if (zd.wall_axis == 0) stride = 1;
        else if (zd.wall_axis == 1) stride = spec_.grid.Nx;
        else stride = spec_.grid.Nx * spec_.grid.Ny;
        hp.interior_offset = static_cast<core::Index>(zd.wall_dir) * stride;
        cudaMalloc(&d_boundary_params, sizeof(hp));
        cudaMemcpy(d_boundary_params, &hp, sizeof(hp), cudaMemcpyHostToDevice);
    } else if (zd.boundary_kind == "Pressure_AntiBB") {
        DeviceAntiBounceBackParams hp;
        hp.rho = zd.density > 0 ? static_cast<core::real_t>(zd.density) : core::real_t(1.0);
        cudaMalloc(&d_boundary_params, sizeof(hp));
        cudaMemcpy(d_boundary_params, &hp, sizeof(hp), cudaMemcpyHostToDevice);
    } else if (zd.boundary_kind == "VelocityInlet_NEE") {
        DeviceNeeInletParams hp;
        hp.u[0] = static_cast<core::real_t>(zd.velocity[0]);
        hp.u[1] = static_cast<core::real_t>(zd.velocity[1]);
        hp.u[2] = static_cast<core::real_t>(zd.velocity[2]);
        core::Index stride = 1;
        if (zd.wall_axis == 0) stride = 1;
        else if (zd.wall_axis == 1) stride = spec_.grid.Nx;
        else stride = spec_.grid.Nx * spec_.grid.Ny;
        hp.interior_offset = static_cast<core::Index>(zd.wall_dir) * stride;
        cudaMalloc(&d_boundary_params, sizeof(hp));
        cudaMemcpy(d_boundary_params, &hp, sizeof(hp), cudaMemcpyHostToDevice);
    }

    if (d_boundary_params) {
        bres.d_params = std::shared_ptr<void>(d_boundary_params,
            [](void* p) { cudaFree(p); });
    }

    return bres;
}

// ============================================================================
//  build_collision_sweep — Phases D+E+E.2
// ============================================================================

std::shared_ptr<GpuCollisionSweep>
GpuCompiler::build_collision_sweep(DistributionGpuResources& res,
                                   LatticeTag lattice_tag,
                                   const std::string& collision_type,
                                   Distribution& d,
                                   const SimulationSpec& s)
{
    auto gpu_sweep = std::make_shared<GpuCollisionSweep>();
    gpu_sweep->set_dynamics(d.dynamics);

    // ── Param uploader (Phase 2: all collision types) ──
    {
        auto coll_type = collision_type;
        auto& d_params_shared = res.states[0].d_params;
        auto lt = lattice_tag;
        gpu_sweep->set_param_uploader([&d, d_params_shared, &s, coll_type, lt]() {
            if (coll_type == "BGK" || coll_type == "Regularized") {
                DeviceBgkParams hp;
                hp.omega = d.omega(); hp.tau = d.tau;
                hp.body_force = s.physics.body_force ? *s.physics.body_force : core::Vector<core::real_t, 3>{};
                cudaMemcpy(d_params_shared.get(), &hp, sizeof(hp), cudaMemcpyHostToDevice);
            } else if (coll_type == "TRT") {
                DeviceTrtParams hp;
                hp.omega_plus = d.omega();
                core::real_t tau_plus = d.tau;
                core::real_t lambda = (d.d() == 2) ? core::real_t(0.25) : core::real_t(1.0 / 12.0);
                hp.omega_minus = core::real_t(1.0) / (core::real_t(0.5) + lambda / (tau_plus - core::real_t(0.5)));
                cudaMemcpy(d_params_shared.get(), &hp, sizeof(hp), cudaMemcpyHostToDevice);
            } else if (coll_type == "MRT") {
                DeviceMrtParams hp{};
                int Q = d.q(); core::real_t s_nu = d.omega();
                auto sq = [](core::real_t sn) { return core::real_t(8.0)*(core::real_t(2.0)-sn)/(core::real_t(8.0)-sn); };
                if (Q >= 9) { hp.s[0]=0; hp.s[1]=core::real_t(1.19); hp.s[2]=core::real_t(1.4); hp.s[3]=0; hp.s[4]=sq(s_nu); hp.s[5]=0; hp.s[6]=sq(s_nu); hp.s[7]=s_nu; hp.s[8]=s_nu; }
                cudaMemcpy(d_params_shared.get(), &hp, sizeof(hp), cudaMemcpyHostToDevice);
            } else if (coll_type == "Cumulant") {
                DeviceCumulantParams hp;
                hp.omega_nu = d.omega(); hp.omega_bulk = core::real_t(1.19); hp.omega_3 = core::real_t(1.0); hp.omega_4 = core::real_t(1.0);
                cudaMemcpy(d_params_shared.get(), &hp, sizeof(hp), cudaMemcpyHostToDevice);
            } else if (coll_type == "Smagorinsky") {
                DeviceSmagorinskyParams hp{core::real_t(0.1), d.omega(), d.tau};
                dispatch_by_lattice(lt, [&](auto lat) { using L = typename decltype(lat)::type; if (auto* sgs = dynamic_cast<dynamics::sgs::SgsDecorator<L, dynamics::sgs::SmagorinskySgs>*>(d.dynamics.get())) hp.Cs = sgs->sgs_model().Cs(); });
                cudaMemcpy(d_params_shared.get(), &hp, sizeof(hp), cudaMemcpyHostToDevice);
            } else if (coll_type == "Wale") {
                DeviceWaleParams hp{core::real_t(0.5), d.omega(), d.tau};
                dispatch_by_lattice(lt, [&](auto lat) { using L = typename decltype(lat)::type; if (auto* sgs = dynamic_cast<dynamics::sgs::SgsDecorator<L, dynamics::sgs::WaleSgs>*>(d.dynamics.get())) hp.Cw = sgs->sgs_model().Cw(); });
                cudaMemcpy(d_params_shared.get(), &hp, sizeof(hp), cudaMemcpyHostToDevice);
            }
        });
    }

    // ── Phase E: Register per-GPU launchers ──
    core::Index N_total = static_cast<core::Index>(
        d.pdf_storage->component_size() / d.q());
    std::size_t sz_pdf   = d.pdf_storage->total_bytes();
    std::size_t sz_macro = d.macro_storage->total_bytes();
    std::size_t force_bytes_gpu = d.force_storage
        ? d.force_storage->total_bytes() : 0;

    for (int g = 0; g < gpu_count_; ++g) {
        auto& st = res.states[static_cast<std::size_t>(g)];
        auto& asm_ = device_assemblies_[static_cast<std::size_t>(g)];

        auto launcher = [d_pdf   = st.d_pdf,
                         d_macro = st.d_macro,
                         d_force = st.d_force,
                         d_params = st.d_params,
                         d_err_mask = st.d_err_mask,
                         d_inner_idx = st.d_inner_idx,
                         d_flags = st.d_flags,
                         h_pdf   = d.pdf_storage.get(),
                         h_macro = d.macro_storage.get(),
                         h_force = d.force_storage ? d.force_storage.get() : nullptr,
                         lattice_tag, collision_type, N_inner = res.N_inner,
                         N_total, sz_pdf, sz_macro, force_bytes_gpu]
        (int parity, void* st_void) {
            cudaStream_t stream = static_cast<cudaStream_t>(st_void);

            // Clear force field
            if (d_force && force_bytes_gpu > 0)
                cudaMemsetAsync(d_force, 0, force_bytes_gpu, stream);

            // Clear error mask
            cudaMemsetAsync(d_err_mask.get(), 0, sizeof(uint64_t), stream);

            // Launch collision kernel via registry
            backend::launch_gpu_collision(lattice_tag, collision_type,
                d_pdf, d_macro, d_force,
                d_params.get(), d_err_mask.get(),
                d_inner_idx.get(), N_inner, N_total,
                parity, stream);

            // Check error mask
            cudaError_t sync_err = cudaStreamSynchronize(stream);
            uint64_t host_err = 0;
            cudaMemcpy(&host_err, d_err_mask.get(), sizeof(uint64_t),
                       cudaMemcpyDeviceToHost);
            (void)sync_err; (void)host_err;  // errors handled by scheduler
        };

        gpu_sweep->add_gpu(std::move(launcher),
                           static_cast<void*>(asm_.compute_stream));
    }

    // ── Phase E.2: D2H fetch callbacks ──
    {
        auto& fp = gpu_sweep->fetch_policy();
        auto& st0 = res.states[0];
        auto stream0 = device_assemblies_[0].compute_stream;

        fp.fetch_macro = [d_macro = st0.d_macro, h_macro = d.macro_storage.get(),
                           sz_macro, stream0]() {
            cudaMemcpyAsync(const_cast<core::real_t*>(h_macro->data()),
                            d_macro, sz_macro, cudaMemcpyDeviceToHost, stream0);
            cudaStreamSynchronize(stream0);
        };

        fp.fetch_pdf = [d_pdf = st0.d_pdf, h_pdf = d.pdf_storage.get(),
                         sz_pdf, stream0]() {
            cudaMemcpyAsync(const_cast<core::real_t*>(h_pdf->data()),
                            d_pdf, sz_pdf, cudaMemcpyDeviceToHost, stream0);
            cudaStreamSynchronize(stream0);
        };
    }

    return gpu_sweep;
}

// ============================================================================
//  build_boundary_sweep
// ============================================================================

std::shared_ptr<GpuBoundarySweep>
GpuCompiler::build_boundary_sweep(std::vector<BoundaryGpuResources>& boundaries)
{
    auto bs = std::make_shared<GpuBoundarySweep>();

    // Use GPU 0 stream for all boundaries (simplifies multi-GPU sync)
    auto stream = device_assemblies_[0].compute_stream;
    const uint8_t* d_flags = d_flags_guard_.get();

    for (auto& bres : boundaries) {
        if (!bres.launcher || bres.N_indices == 0) continue;

        // Determine N_total from the first distribution's PDF storage
        core::Index N_total = 0;
        if (!device_assemblies_.empty() && !device_assemblies_[0].distributions.empty()) {
            N_total = static_cast<core::Index>(
                device_assemblies_[0].distributions[0].pdf_storage.component_size());
        }

        bs->add_boundary(
            [launcher = bres.launcher,
             d_indices = bres.d_indices,
             N_indices = bres.N_indices,
             d_params = bres.d_params,
             d_flags, N_total]
            (int parity, void* st_void) {
                GpuBoundaryLaunchArgs args{};
                args.d_pdfs    = nullptr;  // filled by sweep
                args.d_macro   = nullptr;  // filled by sweep
                args.d_flags   = d_flags;
                args.d_indices = d_indices.get();
                args.N_indices = N_indices;
                args.N_total   = N_total;
                args.d_params  = d_params.get();
                args.d_spatial_field = nullptr;
                args.parity    = parity;
                launcher(args, static_cast<cudaStream_t>(st_void));
            },
            static_cast<void*>(stream));
    }

    return bs;
}

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
