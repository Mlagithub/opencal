#include <OpenCAL/observers/line_probe.hpp>

namespace opencal::observers {

void LineProbe::configure_impl(const pipeline::ObserverFactoryArgs& args)
{
    services_ = &args.services;
    const auto& blk = args.sim.block();
    if (!blk.distributions.empty())
        macro_ = blk.distributions[0].macro_field();
    // 力矩表示下装配层没有宏观场，宏观能力由 services 提供。
    if (!macro_.has_value())
        macro_ = args.services.macro(0);
    ASSERT_ENSURE(macro_.has_value(), InvalidArgument, "LineProbe",
                  "LineProbe requires a macroscopic field view");

    LineSpec spec;
    spec.axis = static_cast<int>(
        core::get_val_or<int64_t>(args.config, "axis", int64_t(1)));
    spec.x = static_cast<core::Index>(
        core::get_val_or<int64_t>(args.config, "x", int64_t(0)));
    spec.y = static_cast<core::Index>(
        core::get_val_or<int64_t>(args.config, "y", int64_t(0)));
    spec.z = static_cast<core::Index>(
        core::get_val_or<int64_t>(args.config, "z", int64_t(0)));
    spec.start = core::get_val_or<int64_t>(args.config, "start", int64_t(-1));
    spec.end = core::get_val_or<int64_t>(args.config, "end", int64_t(-1));

    line_nodes_ = build_line_nodes(*macro_, spec);

    configure_csv(std::string(args.output_path), args.interval,
                  {"X", "Y", "Z", "rho", "ux", "uy", "uz"}, false);
}

std::vector<core::real_t> LineProbe::compute(core::Index /*step*/,
                                             int /*parity*/) const
{
    // 力矩表示的宏观场是采样时现算的，每步都必须重新取，不能只靠配置阶段
    // 存下来的那份视图。
    std::optional<domain::MacroFieldView> live;
    if (services_ != nullptr)
        live = services_->macro(0);
    const domain::MacroFieldView& view = live.has_value() ? *live : *macro_;

    std::vector<core::real_t> vals;
    vals.reserve(line_nodes_.size() * 3);
    for (auto idx : line_nodes_) {
        vals.push_back(view.rho(idx));
        vals.push_back(view.ux(idx));
        vals.push_back(view.uy(idx));
    }
    return vals;
}

void LineProbe::write_rows(core::Index step, int parity) const
{
    const auto values = compute(step, parity);
    const core::Index nx = macro_->nx();
    const core::Index ny = macro_->ny();
    for (std::size_t k = 0; k < line_nodes_.size(); ++k) {
        const core::Index idx = line_nodes_[k];
        out_ << step << ',' << idx % nx << ',' << (idx / nx) % ny << ','
             << idx / (nx * ny) << ',' << values[3 * k] << ','
             << values[3 * k + 1] << ',' << values[3 * k + 2] << '\n';
    }
}

} // namespace opencal::observers
