#pragma once

/// @file  core/math/tensor.hpp
/// @brief Rank-2 and rank-3 tensor types for LBM physics.
///
/// These complement the existing Vector<T,D> (rank 1) in vector.hpp.
/// Together they cover all tensor ranks needed by the LBM:
///   - Rank 0:  scalar (T)
///   - Rank 1:  Vector<T,D>    — velocity, force, lattice direction
///   - Rank 2:  Tensor2<T,D>   — velocity gradient, Reynolds stress, MRT matrix
///   - Rank 3:  Tensor3<T,D>   — third-order moment (thermal LBM energy flux)
///
/// Design:
///   - Flat std::array storage (row-major).  AoS layout — suitable for
///     function parameters and local temporaries.  SoA for field storage
///     is handled externally by FieldStorage.
///   - All methods are constexpr where possible.
///   - Approximately 120 lines for Tensor2 + 50 lines for Tensor3.
///   - No expression templates, no allocator customization — just the
///     operations that LBM physics actually needs.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <array>
#include <cmath>
#include <OpenCAL/core/assert_policy.hpp>

namespace opencal::core {

// =============================================================================
// Tensor2<Dim, T>  —  rank-2 dyadic / matrix
// =============================================================================

/// Rank-2 Cartesian tensor (dim × dim matrix).
///
/// Storage: flat row-major — element (i, j) is at data[i * Dim + j].
///
/// Typical LBM uses:
///   - Velocity gradient  ∂_j u_i  (non-symmetric)
///   - Reynolds stress    ⟨u_i' u_j'⟩  (symmetric)
///   - MRT transformation matrix  M_{k,i}
///   - SGS eddy-viscosity stress  τ_{ij}
template <int Dim, typename T = real_t>
struct Tensor2 {
    static constexpr int dimension = Dim;
    std::array<T, Dim * Dim> data{};

    // ---- Element access ----

    T& operator()(int i, int j) {
        ASSERT_INDEX_IN(static_cast<std::size_t>(i), static_cast<std::size_t>(Dim));
        ASSERT_INDEX_IN(static_cast<std::size_t>(j), static_cast<std::size_t>(Dim));
        return data[i * Dim + j];
    }
    const T& operator()(int i, int j) const {
        ASSERT_INDEX_IN(static_cast<std::size_t>(i), static_cast<std::size_t>(Dim));
        ASSERT_INDEX_IN(static_cast<std::size_t>(j), static_cast<std::size_t>(Dim));
        return data[i * Dim + j];
    }

    // ---- Arithmetic ----

    Tensor2& operator+=(const Tensor2& o) {
        for (int k = 0; k < Dim * Dim; ++k) data[k] += o.data[k];
        return *this;
    }
    Tensor2& operator-=(const Tensor2& o) {
        for (int k = 0; k < Dim * Dim; ++k) data[k] -= o.data[k];
        return *this;
    }
    Tensor2& operator*=(T s) {
        for (int k = 0; k < Dim * Dim; ++k) data[k] *= s;
        return *this;
    }

    Tensor2 operator+(const Tensor2& o) const { Tensor2 r = *this; r += o; return r; }
    Tensor2 operator-(const Tensor2& o) const { Tensor2 r = *this; r -= o; return r; }
    Tensor2 operator*(T s) const { Tensor2 r = *this; r *= s; return r; }
    friend Tensor2 operator*(T s, const Tensor2& t) { return t * s; }

    // ---- Linear algebra ----

    /// Trace:  T_{ii}
    T trace() const {
        T sum = 0;
        for (int i = 0; i < Dim; ++i) sum += (*this)(i, i);
        return sum;
    }

    /// Double contraction:  T_{ij} S_{ij}
    T double_contract(const Tensor2& o) const {
        T sum = 0;
        for (int k = 0; k < Dim * Dim; ++k) sum += data[k] * o.data[k];
        return sum;
    }

    /// Symmetric part:  ½ (T + T^T)
    Tensor2 sym() const {
        Tensor2 r;
        for (int i = 0; i < Dim; ++i)
            for (int j = 0; j < Dim; ++j)
                r(i, j) = T(0.5) * ((*this)(i, j) + (*this)(j, i));
        return r;
    }

    /// Deviatoric part:  T - (1/Dim) tr(T) I
    Tensor2 dev() const {
        T invD = T(1) / T(Dim);
        T tr = trace();
        Tensor2 r = *this;
        for (int i = 0; i < Dim; ++i) r(i, i) -= invD * tr;
        return r;
    }

    /// Frobenius norm squared:  T_{ij} T_{ij}
    T norm_sq() const { return double_contract(*this); }

    /// Frobenius norm
    T norm() const { return std::sqrt(norm_sq()); }

    // ---- Matrix operations ----

    /// Matrix-vector product:  w_i = T_{ij} v_j
    Vector<T, Dim> contract1(const Vector<T, Dim>& v) const {
        Vector<T, Dim> w{};
        for (int i = 0; i < Dim; ++i)
            for (int j = 0; j < Dim; ++j)
                w[i] += (*this)(i, j) * v[j];
        return w;
    }

    /// Matrix-matrix product:  R_{ij} = T_{ik} U_{kj}
    Tensor2 matmul(const Tensor2& U) const {
        Tensor2 R;
        for (int i = 0; i < Dim; ++i)
            for (int j = 0; j < Dim; ++j)
                for (int k = 0; k < Dim; ++k)
                    R(i, j) += (*this)(i, k) * U(k, j);
        return R;
    }

    // ---- Factory functions ----

    /// Outer product (dyadic):  a_i b_j
    static Tensor2 outer(const Vector<T, Dim>& a, const Vector<T, Dim>& b) {
        Tensor2 r;
        for (int i = 0; i < Dim; ++i)
            for (int j = 0; j < Dim; ++j)
                r(i, j) = a[i] * b[j];
        return r;
    }

    /// Identity tensor
    static Tensor2 identity() {
        Tensor2 r;
        for (int i = 0; i < Dim; ++i) r(i, i) = T(1);
        return r;
    }

    /// Zero tensor
    static Tensor2 zero() { return {}; }
};

// =============================================================================
// Tensor3<Dim, T>  —  rank-3 tensor (third-order moment)
// =============================================================================

/// Rank-3 Cartesian tensor (dim × dim × dim).
///
/// Storage: flat — element (i, j, k) is at data[(i * Dim + j) * Dim + k].
///
/// Typical LBM uses:
///   - Third-order moment  Σ c_{iα} c_{iβ} c_{iγ} f_i  (thermal LBM)
///   - Energy flux closure in higher-order regularized LBM
template <int Dim, typename T = real_t>
struct Tensor3 {
    static constexpr int dimension = Dim;
    std::array<T, Dim * Dim * Dim> data{};

    // ---- Element access ----

    T& operator()(int i, int j, int k) {
        ASSERT_INDEX_IN(static_cast<std::size_t>(i), static_cast<std::size_t>(Dim));
        ASSERT_INDEX_IN(static_cast<std::size_t>(j), static_cast<std::size_t>(Dim));
        ASSERT_INDEX_IN(static_cast<std::size_t>(k), static_cast<std::size_t>(Dim));
        return data[(i * Dim + j) * Dim + k];
    }
    const T& operator()(int i, int j, int k) const {
        ASSERT_INDEX_IN(static_cast<std::size_t>(i), static_cast<std::size_t>(Dim));
        ASSERT_INDEX_IN(static_cast<std::size_t>(j), static_cast<std::size_t>(Dim));
        ASSERT_INDEX_IN(static_cast<std::size_t>(k), static_cast<std::size_t>(Dim));
        return data[(i * Dim + j) * Dim + k];
    }

    // ---- Operations ----

    /// Double contraction with a rank-2 tensor over the last two indices:
    ///   v_i = T_{ijk} M_{jk}
    Vector<T, Dim> contract2(const Tensor2<Dim, T>& M) const {
        Vector<T, Dim> v{};
        for (int i = 0; i < Dim; ++i)
            for (int j = 0; j < Dim; ++j)
                for (int k = 0; k < Dim; ++k)
                    v[i] += (*this)(i, j, k) * M(j, k);
        return v;
    }

    /// Full contraction with a rank-3 tensor:  T_{ijk} U_{ijk}
    T triple_contract(const Tensor3& o) const {
        T sum = 0;
        for (int n = 0; n < Dim * Dim * Dim; ++n) sum += data[n] * o.data[n];
        return sum;
    }

    // ---- Factory functions ----

    /// Outer product of a vector with a rank-2 tensor:
    ///   T_{ijk} = a_i * M_{jk}
    static Tensor3 outer_vec_mat2(const Vector<T, Dim>& a, const Tensor2<Dim, T>& M) {
        Tensor3 r;
        for (int i = 0; i < Dim; ++i)
            for (int j = 0; j < Dim; ++j)
                for (int k = 0; k < Dim; ++k)
                    r(i, j, k) = a[i] * M(j, k);
        return r;
    }

    /// Triple outer product:  T_{ijk} = a_i * b_j * c_k
    static Tensor3 outer(const Vector<T, Dim>& a, const Vector<T, Dim>& b,
                         const Vector<T, Dim>& c) {
        Tensor3 r;
        for (int i = 0; i < Dim; ++i)
            for (int j = 0; j < Dim; ++j)
                for (int k = 0; k < Dim; ++k)
                    r(i, j, k) = a[i] * b[j] * c[k];
        return r;
    }

    /// Zero tensor
    static Tensor3 zero() { return {}; }
};

} // namespace opencal::core
