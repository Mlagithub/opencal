#pragma once
// ============================================================================
//  storage_view.hpp — typed views over BasicFieldStorage<StorageT>
// ============================================================================
//
//  Accessors load into core::compute_t and store back through ValueCodec, so
//  collision and moment kernels never depend on the element type in memory.
//  Values are returned by value because a conversion may be required.
//
//  The reference-returning PdfView/MacroView serve the distribution pipeline;
//  these views serve storage-typed fields.
//
//  Layout is component-major with padded stride, matching BasicFieldStorage:
//    component(c)[i]                      → data[c * padded_nodes + i]
//    pdf: (parity, q, idx)                → data[parity * Q * padded + q * padded + idx]

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/storage_codec.hpp>

namespace opencal::domain
{

    // ============================================================================
    //  MacroStorageView — rho, ux, uy, uz
    // ============================================================================

    template <class StorageT = core::real_t>
    class MacroStorageView
    {
    public:
        using storage_t = StorageT;
        using codec_t = ValueCodec<StorageT>;
        using params_t = typename codec_t::Params;

        explicit MacroStorageView(BasicFieldStorage<StorageT> &storage,
                                  const params_t &params = params_t{})
            : rho_(storage.component(0)),
              ux_(storage.component(1)),
              uy_(storage.component(2)),
              uz_(storage.component(3)),
              num_nodes_(storage.num_nodes()),
              params_(params)
        {
        }

        core::Index num_nodes() const { return num_nodes_; }
        const params_t &params() const { return params_; }

        core::compute_t rho(core::Index i) const { return codec_t::load(rho_[i], params_); }
        core::compute_t ux(core::Index i) const { return codec_t::load(ux_[i], params_); }
        core::compute_t uy(core::Index i) const { return codec_t::load(uy_[i], params_); }
        core::compute_t uz(core::Index i) const { return codec_t::load(uz_[i], params_); }

        void set_rho(core::Index i, core::compute_t v) { rho_[i] = codec_t::store(v, params_); }
        void set_ux(core::Index i, core::compute_t v) { ux_[i] = codec_t::store(v, params_); }
        void set_uy(core::Index i, core::compute_t v) { uy_[i] = codec_t::store(v, params_); }
        void set_uz(core::Index i, core::compute_t v) { uz_[i] = codec_t::store(v, params_); }

        template <int D>
        core::Vector<core::compute_t, D> velocity(core::Index i) const
        {
            core::Vector<core::compute_t, D> u;
            u[0] = ux(i);
            if constexpr (D >= 2)
                u[1] = uy(i);
            if constexpr (D >= 3)
                u[2] = uz(i);
            return u;
        }

    private:
        StorageT *rho_;
        StorageT *ux_;
        StorageT *uy_;
        StorageT *uz_;
        core::Index num_nodes_;
        params_t params_;
    };

    // ============================================================================
    //  ScalarStorageView — one scalar per node
    // ============================================================================

    template <class StorageT = core::real_t>
    class ScalarStorageView
    {
    public:
        using storage_t = StorageT;
        using codec_t = ValueCodec<StorageT>;
        using params_t = typename codec_t::Params;

        explicit ScalarStorageView(BasicFieldStorage<StorageT> &storage,
                                   const params_t &params = params_t{})
            : data_(storage.component(0)),
              num_nodes_(storage.num_nodes()),
              params_(params)
        {
        }

        core::Index num_nodes() const { return num_nodes_; }
        const params_t &params() const { return params_; }

        core::compute_t value(core::Index i) const { return codec_t::load(data_[i], params_); }
        void set_value(core::Index i, core::compute_t v) { data_[i] = codec_t::store(v, params_); }

    private:
        StorageT *data_;
        core::Index num_nodes_;
        params_t params_;
    };

    // ============================================================================
    //  PdfStorageView — parity-major SoA, mirroring PdfView's indexing
    // ============================================================================

    template <typename Lattice, class StorageT = core::real_t>
    class PdfStorageView
    {
    public:
        using storage_t = StorageT;
        using codec_t = ValueCodec<StorageT>;
        using params_t = typename codec_t::Params;

        PdfStorageView(BasicFieldStorage<StorageT> &storage,
                       core::Index nx, core::Index ny, core::Index nz,
                       const params_t &params = params_t{})
            : data_(storage.data()),
              num_nodes_(storage.num_nodes()),
              stride_(storage.padded_nodes()),
              nx_(nx), ny_(ny), nz_(nz),
              params_(params)
        {
        }

        core::Index num_nodes() const { return num_nodes_; }
        core::Index nx() const { return nx_; }
        core::Index ny() const { return ny_; }
        core::Index nz() const { return nz_; }
        const params_t &params() const { return params_; }

        core::compute_t f(core::Index idx, int q, int parity) const
        {
            return codec_t::load(data_[offset(idx, q, parity)], params_);
        }

        void set_f(core::Index idx, int q, int parity, core::compute_t v)
        {
            data_[offset(idx, q, parity)] = codec_t::store(v, params_);
        }

    private:
        core::Index offset(core::Index idx, int q, int parity) const
        {
            return static_cast<core::Index>(parity) * (static_cast<core::Index>(Lattice::Q) * stride_) +
                   static_cast<core::Index>(q) * stride_ + idx;
        }

        StorageT *data_;
        core::Index num_nodes_;
        core::Index stride_;
        core::Index nx_, ny_, nz_;
        params_t params_;
    };

} // namespace opencal::domain
