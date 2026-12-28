// ============================================================================
//  mpi_halo_exchange.cpp — PDF halo exchange adapter implementation
// ============================================================================

#include <OpenCAL/pipeline/pdf/mpi_halo_exchange.hpp>

#include <OpenCAL/communication/block_halo_plan.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <cstddef>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace opencal::pipeline::pdf
{
    void MpiHaloExchange::init(LocalDomain domain, SimulationAssembly &sim,
                               std::unique_ptr<communication::IHaloTransport> transport,
                               std::unique_ptr<IHaloPackStrategy> pack_strategy)
    {
        initialized_ = false;
        engine_.reset();

        std::string local_error;
        try
        {
            ASSERT_ENSURE(pack_strategy != nullptr, ConfigValidationFailed, "HaloExchange",
                          "a halo pack strategy is required");
            ASSERT_ENSURE(transport != nullptr, ConfigValidationFailed, "HaloExchange",
                          "a halo transport is required");
            ASSERT_ENSURE(domain.blocks.size() == sim.blocks.size(), InvalidArgument,
                          "HaloExchange", "local block count and assembly block count disagree");
            for (std::size_t local_index = 0; local_index < sim.blocks.size(); ++local_index)
                ASSERT_ENSURE(domain.blocks[local_index].block_id() ==
                                  sim.blocks[local_index].block_id(),
                              InvalidArgument, "HaloExchange",
                              "local block order disagrees with the decomposition");

            // Codecs keep references to the distribution storage, which is
            // stable for the lifetime of the assembly.
            std::vector<std::vector<std::unique_ptr<communication::IHaloCodec>>> codecs;
            codecs.reserve(sim.blocks.size());
            for (auto &block_domain : sim.blocks)
            {
                std::vector<std::unique_ptr<communication::IHaloCodec>> block_codecs;
                block_codecs.reserve(block_domain.distributions.size());
                for (auto &dist : block_domain.distributions)
                    block_codecs.push_back(pack_strategy->make_codec(dist));
                codecs.push_back(std::move(block_codecs));
            }

            communication::BlockHaloPlan plan =
                communication::BlockHaloPlan::from_block_infos(domain.blocks);
            engine_.init(std::move(plan), std::move(transport), std::move(codecs), "HaloExchange");
            engine_.prepare_device(/*fallback_on_error=*/false);
        }
        catch (const std::exception &error)
        {
            local_error = error.what();
        }

        if (communication::MpiGuard::instance().enabled())
        {
            const bool all_ok = communication::global_land(local_error.empty());
            if (!all_ok)
                throw ConfigValidationFailed(
                    "HaloExchange",
                    local_error.empty() ? "halo plan rejected on another rank" : local_error);
        }
        else if (!local_error.empty())
        {
            throw ConfigValidationFailed("HaloExchange", local_error);
        }

        engine_.verify_symmetry();
        initialized_ = true;
        OPENCAL_DEBUG("MpiHaloExchange: ", engine_.message_count(), " cross-rank halo buffer(s), ",
                      engine_.local_copy_count(), " same-rank copy pair(s), ", sim.blocks.size(),
                      " block(s)");
    }

    void MpiHaloExchange::begin(int parity)
    {
        if (!initialized_)
            return;
        engine_.begin(parity, true);
    }

    void MpiHaloExchange::end()
    {
        if (!initialized_)
            return;
        engine_.end(false);
    }

    bool MpiHaloExchange::uses_device_transfer() const
    {
        return engine_.device_buffers_allocated();
    }

    std::size_t MpiHaloExchange::message_count() const
    {
        return engine_.message_count();
    }

    std::size_t MpiHaloExchange::message_bytes() const
    {
        return engine_.message_bytes();
    }

    std::size_t MpiHaloExchange::local_copy_count() const
    {
        return engine_.local_copy_count();
    }

    std::size_t MpiHaloExchange::deduplicated_directions() const
    {
        return engine_.deduplicated_directions();
    }

} // namespace opencal::pipeline::pdf
