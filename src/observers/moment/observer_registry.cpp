#include <OpenCAL/observers/moment/observer_registry.hpp>

#include <fstream>
#include <utility>

namespace opencal::observers::moment
{

namespace
{

class KineticEnergyObserver final : public core::IObserver
{
public:
    explicit KineticEnergyObserver(const MomentObserverArgs &args)
        : sample_(args.kinetic_energy), out_(args.output_path)
    {
        interval_ = args.interval;
        if (out_.good())
            out_ << "Step,KineticEnergy\n";
    }

    void process(core::Index step, int /*parity*/) const override
    {
        if (!out_.good() || !sample_)
            return;
        out_ << step << ',' << sample_() << '\n';
    }

private:
    std::function<double()> sample_;
    mutable std::ofstream out_;
};

class SpectrumObserver final : public core::IObserver
{
public:
    explicit SpectrumObserver(const MomentObserverArgs &args)
        : sample_(args.write_spectrum), out_(args.output_path)
    {
        interval_ = args.interval;
        if (out_.good())
            out_ << "Step,Shell,Energy\n";
    }

    void process(core::Index step, int /*parity*/) const override
    {
        if (!out_.good() || !sample_)
            return;
        sample_(out_, step);
    }

private:
    std::function<void(std::ostream &, core::Index)> sample_;
    mutable std::ofstream out_;
};

} // namespace

MomentObserverRegistry &moment_observer_registry()
{
    static MomentObserverRegistry registry = [] {
        MomentObserverRegistry r;
        r.regist("KineticEnergy",
                 [](const MomentObserverArgs &args)
                     -> std::shared_ptr<core::IObserver> {
                     return std::make_shared<KineticEnergyObserver>(args);
                 });
        r.regist("KineticEnergySpectrum",
                 [](const MomentObserverArgs &args)
                     -> std::shared_ptr<core::IObserver> {
                     return std::make_shared<SpectrumObserver>(args);
                 });
        return r;
    }();
    return registry;
}

} // namespace opencal::observers::moment
