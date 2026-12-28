#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/initialization/conditions/model_default.hpp>
#include <OpenCAL/initialization/conditions/rest.hpp>
#include <OpenCAL/initialization/conditions/taylor_green_vortex.hpp>
#include <OpenCAL/initialization/conditions/uniform_flow.hpp>
#include <OpenCAL/initialization/initial_condition_registry.hpp>
#include <OpenCAL/initialization/projector.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <paramweave/parameter.h>

#include <algorithm>
#include <cctype>
#include <string>

namespace opencal::initialization
{

    namespace
    {

        /// One resolved `InitialCondition` entry.  Kept local to this TU: the initial
        /// condition is the component that owns its parameters, so no public mirror
        /// type is needed.
        struct ParsedCondition
        {
            std::string type = "ModelDefault";
            cfg::View params{nullptr};
            InitRegion region = InitRegion::All;
        };

        /// Parse `InitialCondition` (single object or `conditions` list) from the
        /// YAML root.  A missing section resolves to the model default (a no-op).
        std::vector<ParsedCondition> parse_initial_conditions(cfg::View root)
        {
            std::vector<ParsedCondition> result;

            auto parse_one = [](cfg::View view)
            {
                ParsedCondition condition;
                condition.type =
                    paramweave::get_or_default<paramweave::InitialconditionTypeKey>(view);
                condition.params = view;

                auto region =
                    paramweave::get_or_default<paramweave::InitialconditionRegionKey>(view);
                std::transform(region.begin(), region.end(), region.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                condition.region = (region == "fluid") ? InitRegion::Fluid : InitRegion::All;
                return condition;
            };

            auto init_view = paramweave::get_if_present<paramweave::InitialconditionKey>(root);
            if (!init_view)
            {
                result.push_back(ParsedCondition{});
                return result;
            }

            auto conditions =
                paramweave::get_if_present<paramweave::InitialconditionConditionsKey>(*init_view);
            if (conditions)
            {
                auto array = conditions->array_view();
                if (array && array->size() > 0)
                {
                    for (std::size_t i = 0; i < array->size(); ++i)
                    {
                        auto item = conditions->at(i);
                        if (item)
                            result.push_back(parse_one(item.value()));
                    }
                    if (result.empty())
                        result.push_back(ParsedCondition{});
                    return result;
                }
            }

            result.push_back(parse_one(*init_view));
            return result;
        }

        template <class Lattice>
        void write_pdf_state(SimulationAssembly::Distribution &d, const InitialFieldSet &f)
        {
            auto &pdfs = d.pdf_view<Lattice>();
            ASSERT_ENSURE(pdfs.num_nodes() == f.n, InvalidArgument, "InitialFieldSet",
                          "field set and PDF storage have different node counts");

            if (d.has_macro_fields && d.macro_view)
            {
                auto &macro = *d.macro_view;
                for (core::Index i = 0; i < f.n; ++i)
                {
                    if (!f.written[i])
                        continue;
                    core::Vector<core::real_t, Lattice::D> u{};
                    for (int a = 0; a < Lattice::D; ++a)
                        u[a] = f.u[a][i];
                    macro.rho(i) = f.rho[i];
                    macro.template set_velocity<Lattice::D>(i, u);
                }
            }

            for (core::Index i = 0; i < f.n; ++i)
            {
                if (!f.written[i])
                    continue;

                core::Vector<core::real_t, Lattice::D> u{};
                for (int a = 0; a < Lattice::D; ++a)
                    u[a] = f.u[a][i];

                for (int q = 0; q < Lattice::Q; ++q)
                {
                    const core::real_t feq = dynamics::compute_feq<Lattice>(q, f.rho[i], u);
                    pdfs.write(i, q, 0) = feq;
                }
            }
        }

        template <int D>
        void write_moment_state(SimulationAssembly::Distribution &d, const InitialFieldSet &f)
        {
            auto &st = d.moment_state<D>();
            ASSERT_ENSURE(st.storage().num_nodes() == f.n, InvalidArgument, "InitialFieldSet",
                          "field set and moment storage have different node counts");

            auto write = [&](auto &state)
            {
                representation::moment::MomentView<D> view{state, st.storage().macro_params(),
                                                           st.storage().pi_params()};
                for (core::Index i = 0; i < f.n; ++i)
                {
                    if (!f.written[i])
                        continue;
                    view.set_rho(i, f.rho[i]);
                    for (int a = 0; a < D; ++a)
                        view.set_u(i, a, f.u[a][i]);
                    for (int c = 0; c < representation::moment::MomentLayout<D>::n_pi; ++c)
                        view.set_pi(i, c, core::real_t(0));
                }
            };

            write(st.storage().current());
            write(st.storage().next());
        }

    } // namespace

    void project_initial_fields(SimulationAssembly::BlockState &blk, const InitialFieldSet &fields,
                                const ModelDefinition &definition)
    {
        if (fields.n == 0)
            return;

        for (const auto &block : definition.blocks)
        {
            if (block.kind != BlockKind::Fluid)
                continue;

            auto *d = blk.find(block.name);
            if (!d)
                continue;

            if (d->representation == RepresentationKind::Moment)
            {
                switch (d->d())
                {
                case 2:
                    write_moment_state<2>(*d, fields);
                    break;
                case 3:
                    write_moment_state<3>(*d, fields);
                    break;
                default:
                    ASSERT_ENSURE(false, InvalidArgument, "lattice",
                                  "initial condition projection needs a 2D or 3D "
                                  "moment block");
                }
            }
            else
            {
                dispatch_by_lattice(d->lattice_tag,
                                    [&](auto lat)
                                    {
                                        using Lattice = typename decltype(lat)::type;
                                        write_pdf_state<Lattice>(*d, fields);
                                    });
            }
        }
    }

    namespace
    {

        /// 把解析好的初始条件写进一个块。块是取样的单位：节点数、物理标志场和全局
        /// 起点都取自这一块。
        void apply_conditions_to_block(SimulationAssembly &sim, SimulationAssembly::BlockState &blk,
                                       const Config &config,
                                       const std::vector<ParsedCondition> &parsed,
                                       const ModelDefinition &definition)
        {
            const core::Index n = blk.num_nodes();
            if (n == 0)
                return;

            InitialFieldSet fields;
            fields.reset(n, /*write_all=*/0);

            for (const auto &ic_spec : parsed)
            {
                auto condition = InitialConditionRegistry::instance().try_create(ic_spec.type);
                if (!condition)
                {
                    std::string known;
                    for (const auto &key : InitialConditionRegistry::instance().keys())
                    {
                        if (!known.empty())
                            known += ", ";
                        known.append(key.data(), key.size());
                    }
                    ASSERT_ENSURE(false, ConfigValidationFailed, "InitialCondition.type",
                                  "unknown initial condition '" + ic_spec.type +
                                      "'; known: " + known);
                }

                std::vector<std::uint8_t> mask;
                const std::vector<std::uint8_t> *mask_ptr = nullptr;
                if (ic_spec.region == InitRegion::Fluid)
                {
                    mask.resize(n);
                    for (core::Index i = 0; i < n; ++i)
                    {
                        const auto flag = blk.flag_field->get_flag(i);
                        mask[i] = core::is_solid(flag) ? 0 : 1;
                    }
                    mask_ptr = &mask;
                }

                InitContext ctx;
                ctx.nx = blk.nx;
                ctx.ny = blk.ny;
                ctx.nz = blk.nz;
                ctx.dim = blk.nz > 1 ? 3 : 2;
                ctx.origin_x =
                    config.grid.dx[0] > 0.0 ? config.grid.domain_min[0] / config.grid.dx[0] : 0.0;
                ctx.origin_y =
                    config.grid.dx[1] > 0.0 ? config.grid.domain_min[1] / config.grid.dx[1] : 0.0;
                ctx.origin_z =
                    config.grid.dx[2] > 0.0 ? config.grid.domain_min[2] / config.grid.dx[2] : 0.0;
                // 分解运行：初始场按全局坐标取样，否则每个块都从同一相位开始，块
                // 之间的初值就对不上。全局内存范围下限已含 halo 偏移，正好等于
                // 本地索引 0 的全局坐标。
                if (blk.distributed || blk.has_block_info)
                {
                    const domain::GridGeometry global_grid(sim.global_domain);
                    const domain::BlockGeometry geometry(blk.info.block, global_grid);
                    const core::LatticeIndex origin = geometry.global_memory_box().lo;
                    ctx.origin_x = static_cast<double>(origin.x);
                    ctx.origin_y = static_cast<double>(origin.y);
                    ctx.origin_z = static_cast<double>(origin.z);
                }
                ctx.mask = mask_ptr;
                // 依赖域尺寸的初始场（如 TGV 的波长）要用全局格点数。显式块几何
                // （串行加密）也按各自层级的全局网格取样。
                const bool global_sampling = sim.use_mpi || blk.has_block_info;
                ctx.domain_nx = global_sampling ? sim.global_domain.Nx : blk.nx;
                ctx.domain_ny = global_sampling ? sim.global_domain.Ny : blk.ny;
                ctx.domain_nz = global_sampling ? sim.global_domain.Nz : blk.nz;
                ctx.params = ic_spec.params;

                condition->apply(ctx, fields);
            }

            project_initial_fields(blk, fields, definition);
        }

    } // namespace

    void apply_initial_conditions(SimulationAssembly &sim, const Config &config,
                                  const preprocessing::PreprocessingResult &prep,
                                  const ModelDefinition &definition)
    {
        (void)prep;

        const auto parsed = parse_initial_conditions(config.root);
        if (parsed.empty())
            return;

        // 初始条件按块填写：每块有自己的节点数、物理标志场和全局起点，共用一份
        // 会让第二块沿用第一块的尺寸与相位。
        for (auto &blk : sim.blocks)
            apply_conditions_to_block(sim, blk, config, parsed, definition);
    }

} // namespace opencal::initialization
