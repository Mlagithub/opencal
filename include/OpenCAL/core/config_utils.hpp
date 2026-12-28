#pragma once
// ============================================================================
//  config_utils.hpp — generic utilities for ConfigWeave view extraction
// ============================================================================

#include <OpenCAL/core/math/vector.hpp>

#include <configweave/config.h>

#include <algorithm>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

namespace opencal::core
{

    // ============================================================================
    //  ParamValue / param_get — generic accessor for variant-based param maps
    // ============================================================================
    //  Used by DistributionSpec, CouplingSpec, interaction_registry, observers,
    //  and Materials iteration in physics models.

    using ParamValue = std::variant<int64_t, double, std::string, bool>;

    template <typename T>
    inline T param_get(const std::map<std::string, ParamValue> &params, const std::string &key,
                       T fallback)
    {
        auto it = params.find(key);
        if (it == params.end())
            return fallback;
        const T *val = std::get_if<T>(&it->second);
        return val ? *val : fallback;
    }

    namespace detail
    {
        template <typename T> inline T extract_value(const cfg::View &view, T default_value)
        {
            if constexpr (std::is_same_v<T, double>)
            {
                // yaml-cpp parses "1.0" as int64_t(1) because as<long long>()
                // succeeds before double is tried.  Try double first, then
                // fall back to int64_t promotion.
                auto d = view.template get<double>();
                if (d)
                    return *d;
                auto i = view.template get<int64_t>();
                if (i)
                    return static_cast<double>(*i);
                return default_value;
            }
            else if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, bool> ||
                               std::is_same_v<T, std::string>)
            {
                return view.template get<T>().value_or(default_value);
            }
            else if constexpr (std::is_floating_point_v<T>)
            {
                // Same int64→float promotion for float
                auto d = view.template get<double>();
                if (d)
                    return static_cast<T>(*d);
                auto i = view.template get<int64_t>();
                if (i)
                    return static_cast<T>(*i);
                return default_value;
            }
            else if constexpr (std::is_integral_v<T>)
            {
                return static_cast<T>(
                    view.template get<int64_t>().value_or(static_cast<int64_t>(default_value)));
            }
            else
            {
                return default_value; // fallback
            }
        }

        template <typename T> inline std::optional<T> extract_opt(const cfg::View &view)
        {
            if constexpr (std::is_same_v<T, double>)
            {
                auto d = view.template get<double>();
                if (d)
                    return *d;
                auto i = view.template get<int64_t>();
                if (i)
                    return static_cast<double>(*i);
                return std::nullopt;
            }
            else if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, bool> ||
                               std::is_same_v<T, std::string>)
            {
                auto res = view.template get<T>();
                if (res)
                    return *res;
                return std::nullopt;
            }
            else if constexpr (std::is_floating_point_v<T>)
            {
                auto d = view.template get<double>();
                if (d)
                    return static_cast<T>(*d);
                auto i = view.template get<int64_t>();
                if (i)
                    return static_cast<T>(*i);
                return std::nullopt;
            }
            else if constexpr (std::is_integral_v<T>)
            {
                auto res = view.template get<int64_t>();
                if (res)
                    return static_cast<T>(*res);
                return std::nullopt;
            }
            else
            {
                return std::nullopt;
            }
        }
    } // namespace detail

    /**
     * @brief Extractor that attempts to get a strongly typed value from a specific path.
     *        If the path doesn't exist or the type mismatches, returns default_value.
     */
    template <typename T>
    inline T get_val_or(const cfg::View &view, std::string_view path, T default_value)
    {
        auto child = view.lookup(path);
        if (!child)
            return default_value;
        return detail::extract_value<T>(child.value(), default_value);
    }

    /**
     * @brief Extractor that attempts to get a strongly typed value directly from a view.
     *        If the type mismatches, returns default_value.
     */
    template <typename T> inline T get_val_or(const cfg::View &view, T default_value)
    {
        return detail::extract_value<T>(view, default_value);
    }

    /**
     * @brief Extractor that attempts to get an optional strongly typed value from a specific path.
     */
    template <typename T>
    inline std::optional<T> get_opt(const cfg::View &view, std::string_view path)
    {
        auto child = view.lookup(path);
        if (!child)
            return std::nullopt;
        return detail::extract_opt<T>(child.value());
    }

    /**
     * @brief Extractor that attempts to get an optional strongly typed value directly from a view.
     */
    template <typename T> inline std::optional<T> get_opt(const cfg::View &view)
    {
        return detail::extract_opt<T>(view);
    }

    /**
     * @brief Extractor that attempts to get a vector of values from an array node.
     */
    template <typename T, size_t N>
    inline core::Vector<T, N> get_vec_or(const cfg::View &view, std::string_view path,
                                         core::Vector<T, N> default_vec = {})
    {
        auto child = view.lookup(path);
        if (!child)
            return default_vec;
        auto arr = child.value().array_view();
        if (!arr)
            return default_vec;

        core::Vector<T, N> res = default_vec;
        for (size_t i = 0; i < (std::min)(N, arr->size()); ++i)
        {
            if (auto n = child.value().at(i))
            {
                res[i] = get_val_or<T>(n.value(), res[i]);
            }
        }
        return res;
    }

    /// Convert axis name string to index: "x"/"X"→0, "y"/"Y"→1, "z"/"Z"→2, default →2.
    inline int axis_index(std::string_view ax)
    {
        if (ax == "x" || ax == "X")
            return 0;
        if (ax == "y" || ax == "Y")
            return 1;
        return 2;
    }

} // namespace opencal::core
