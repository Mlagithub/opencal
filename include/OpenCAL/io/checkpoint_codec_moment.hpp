#pragma once

#include <OpenCAL/io/moment/checkpoint.hpp>
#include <OpenCAL/io/state_codec_moment.hpp>

#include <cstdint>
#include <string>

namespace opencal::io
{

    /**
     * @brief Restart codec entry points for the moment representation.
     *
     * The shared state header records clock, parity, grid and block layout; the
     * moment payload stores both layers in physical order so restoring does not
     * depend on which layer was current.
     */
    template <int D, class MacroT, class PiT> class MomentCheckpointCodec
    {
      public:
        using storage_t = opencal::representation::moment::MomentStorage<D, MacroT, PiT>;
        using info_t = moment::CheckpointInfo;

        static info_t save(const std::string &path, const storage_t &storage, std::uint64_t step,
                           core::real_t omega, int nx = 0, int ny = 0, int nz = 0)
        {
            return moment::save_checkpoint(path, storage, step, omega, nx, ny, nz);
        }

        static info_t load(const std::string &path, storage_t &storage)
        {
            return moment::load_checkpoint(path, storage);
        }
    };

} // namespace opencal::io
