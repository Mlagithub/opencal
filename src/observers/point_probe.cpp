#include <OpenCAL/observers/point_probe.hpp>

namespace opencal::observers {

void PointProbe::configure_impl(const pipeline::ObserverFactoryArgs& args)
{
    services_ = &args.services;
    const auto& blk = args.sim.block();
    if (!blk.distributions.empty())
        macro_ = blk.distributions[0].macro_field();
    // 力矩表示下装配层没有宏观场，宏观能力由 services 提供。
    if (!macro_.has_value())
        macro_ = args.services.macro(0);
    ASSERT_ENSURE(macro_.has_value(), InvalidArgument, "PointProbe",
                  "PointProbe requires a macroscopic field view");

    const core::Index nx = macro_->nx();
    const core::Index ny = macro_->ny();
    const core::Index nz = macro_->nz();

    if (const auto raw = core::get_opt<int64_t>(args.config, "probe_idx")) {
        ASSERT_ENSURE(*raw >= 0, InvalidArgument, "PointProbe",
                      "probe_idx must not be negative");
        probe_idx_ = static_cast<core::Index>(*raw);
        ASSERT_ENSURE(probe_idx_ < nx * ny * nz, InvalidArgument, "PointProbe",
                      "probe_idx exceeds the node count " +
                          std::to_string(nx * ny * nz));
    } else {
        const core::Index x = static_cast<core::Index>(
            core::get_val_or<int64_t>(args.config, "x", int64_t(0)));
        const core::Index y = static_cast<core::Index>(
            core::get_val_or<int64_t>(args.config, "y", int64_t(0)));
        const core::Index z = static_cast<core::Index>(
            core::get_val_or<int64_t>(args.config, "z", int64_t(0)));
        ASSERT_ENSURE(x < nx && y < ny && z < nz, InvalidArgument, "PointProbe",
                      "probe coordinates exceed the grid extent");
        probe_idx_ = x + nx * (y + ny * z);
    }

    configure_csv(std::string(args.output_path), args.interval,
                  {"Density", "VelocityX", "VelocityY", "VelocityZ"}, false);
}

std::vector<core::real_t> PointProbe::compute(core::Index /*step*/,
                                              int /*parity*/) const
{
    refresh_macro_view(services_, macro_);
    return {
        macro_->rho(probe_idx_),
        macro_->ux(probe_idx_),
        macro_->uy(probe_idx_),
        macro_->uz(probe_idx_)
    };
}

} // namespace opencal::observers
