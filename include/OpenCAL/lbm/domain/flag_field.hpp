#pragma once

#include <OpenCAL/lbm/core/types.hpp>
#include <vector>
#include <cstdint>

namespace opencal::lbm::domain {

class FlagField {
    std::vector<uint8_t> flags;
    core::Index size;
public:
    FlagField(core::Index s) : flags(s, 0), size(s) {}

    void set_flag(core::Index idx, uint8_t flag) { flags[idx] = flag; }
    uint8_t get_flag(core::Index idx) const { return flags[idx]; }
    
    core::Index get_size() const { return size; }
};

} // namespace opencal::lbm::domain
