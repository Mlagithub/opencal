#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/io/state_codec_moment.hpp>

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

namespace opencal::io::moment
{

    struct CheckpointInfo
    {
        std::uint64_t step{0};
        core::real_t omega{0};
        int current{0};
        int nx{0}, ny{0}, nz{0};
    };

    template <int D, class MacroT, class PiT>
    CheckpointInfo save_checkpoint(
        const std::string &path,
        const opencal::representation::moment::MomentStorage<D, MacroT, PiT> &storage,
        std::uint64_t step, core::real_t omega, int nx = 0, int ny = 0, int nz = 0)
    {
        auto &mutable_storage =
            const_cast<opencal::representation::moment::MomentStorage<D, MacroT, PiT> &>(storage);
        StateGridInfo grid;
        grid.nx = static_cast<core::Index>(nx);
        grid.ny = static_cast<core::Index>(ny);
        grid.nz = static_cast<core::Index>(nz);
        StateBlockLayout block;
        block.nx = static_cast<core::Index>(nx);
        block.ny = static_cast<core::Index>(ny);
        block.nz = static_cast<core::Index>(nz);
        MomentStateCodec<D, MacroT, PiT> codec(mutable_storage, static_cast<core::Index>(step), -1,
                                               grid, block, omega, StateContainer::Single);
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out)
            throw std::runtime_error("checkpoint: cannot open " + path);
        codec.write(out);
        out.flush();
        if (!out)
            throw std::runtime_error("checkpoint: write failed");
        return CheckpointInfo{step, omega, static_cast<int>(storage.current_index()), nx, ny, nz};
    }

    template <int D, class MacroT, class PiT>
    CheckpointInfo load_checkpoint(
        const std::string &path,
        opencal::representation::moment::MomentStorage<D, MacroT, PiT> &storage)
    {
        MomentStateCodec<D, MacroT, PiT> codec(storage, 0, -1, StateGridInfo{}, StateBlockLayout{},
                                               core::real_t(0), StateContainer::Single);
        std::ifstream in(path, std::ios::binary);
        if (!in)
            throw std::runtime_error("checkpoint: cannot open " + path);
        codec.read(in);
        return CheckpointInfo{static_cast<std::uint64_t>(codec.step()),
                              codec.omega(),
                              codec.parity(),
                              static_cast<int>(codec.grid().nx),
                              static_cast<int>(codec.grid().ny),
                              static_cast<int>(codec.grid().nz)};
    }

} // namespace opencal::io::moment
