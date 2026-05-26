#ifndef OPENCAL_STUDIO_PARAMETER_HPP
#define OPENCAL_STUDIO_PARAMETER_HPP

#include <string>
#include <variant>

namespace OpenCAL_Studio {

enum class ParameterType {
    Int,
    Float,
    Bool
};

struct Parameter {
    std::string name;
    ParameterType type;
    
    // Pointers to the actual variables in the model
    union {
        int* val_int;
        float* val_float;
        bool* val_bool;
    };
    
    // Limits
    union {
        int min_int;
        float min_float;
    };
    union {
        int max_int;
        float max_float;
    };

    // Factory methods for ease of use
    static Parameter createInt(const std::string& name, int* ptr, int min_val, int max_val) {
        Parameter p;
        p.name = name;
        p.type = ParameterType::Int;
        p.val_int = ptr;
        p.min_int = min_val;
        p.max_int = max_val;
        return p;
    }

    static Parameter createFloat(const std::string& name, float* ptr, float min_val, float max_val) {
        Parameter p;
        p.name = name;
        p.type = ParameterType::Float;
        p.val_float = ptr;
        p.min_float = min_val;
        p.max_float = max_val;
        return p;
    }

    static Parameter createBool(const std::string& name, bool* ptr) {
        Parameter p;
        p.name = name;
        p.type = ParameterType::Bool;
        p.val_bool = ptr;
        return p;
    }
};

} // namespace OpenCAL_Studio

#endif // OPENCAL_STUDIO_PARAMETER_HPP
