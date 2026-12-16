// ============================================================================
//  gpu_memory.cu — DeviceFieldStorage implementations + __constant__ definitions
// ============================================================================

#include <OpenCAL/backend/gpu_memory.hpp>  // defines OPENCAL_CUDA_CHECK + CUDA guard

#ifdef OPENCAL_ENABLE_CUDA

#include <cuda_runtime.h>
#include <cstring>
// logger.hpp and assert_policy.hpp are pulled in via gpu_memory.hpp


namespace opencal::backend {

// ============================================================================
//  __constant__ variable definitions (single TU, for separate compilation)
// ============================================================================

__constant__ core::Index d_gather_offsets_D2Q5[5];
__constant__ core::Index d_gather_offsets_D2Q9[9];
__constant__ core::Index d_gather_offsets_D3Q7[7];
__constant__ core::Index d_gather_offsets_D3Q19[19];
__constant__ core::Index d_gather_offsets_D3Q27[27];

template <typename Lattice>
void upload_gather_offsets(const domain::NeighborOffsets<Lattice>& host_offsets) {
    OPENCAL_DEBUG("upload_gather_offsets: Q=", static_cast<int>(Lattice::Q),
                  " bytes=", Lattice::Q * sizeof(core::Index));
    cudaError_t err = cudaSuccess;
    if constexpr (Lattice::Q == 5)       err = cudaMemcpyToSymbol(d_gather_offsets_D2Q5, host_offsets.gather_offset.data(), Lattice::Q * sizeof(core::Index));
    else if constexpr (Lattice::Q == 7)  err = cudaMemcpyToSymbol(d_gather_offsets_D3Q7, host_offsets.gather_offset.data(), Lattice::Q * sizeof(core::Index));
    else if constexpr (Lattice::Q == 9)  err = cudaMemcpyToSymbol(d_gather_offsets_D2Q9, host_offsets.gather_offset.data(), Lattice::Q * sizeof(core::Index));
    else if constexpr (Lattice::Q == 19) err = cudaMemcpyToSymbol(d_gather_offsets_D3Q19, host_offsets.gather_offset.data(), Lattice::Q * sizeof(core::Index));
    else if constexpr (Lattice::Q == 27) err = cudaMemcpyToSymbol(d_gather_offsets_D3Q27, host_offsets.gather_offset.data(), Lattice::Q * sizeof(core::Index));
    // If upload fails, the __constant__ array stays uninitialised → all kernels
    // that call d_gather_offset<L>() will read garbage.  Must not continue.
    ASSERT_ENSURE(err == cudaSuccess, MemoryAllocationFailed,
                  "backend::upload_gather_offsets",
                  cudaGetErrorString(err));
    OPENCAL_DEBUG("upload_gather_offsets: Q=", static_cast<int>(Lattice::Q), " done");
}

template void upload_gather_offsets<core::lattice::D2Q5>(const domain::NeighborOffsets<core::lattice::D2Q5>&);
template void upload_gather_offsets<core::lattice::D2Q9>(const domain::NeighborOffsets<core::lattice::D2Q9>&);
template void upload_gather_offsets<core::lattice::D3Q7>(const domain::NeighborOffsets<core::lattice::D3Q7>&);
template void upload_gather_offsets<core::lattice::D3Q19>(const domain::NeighborOffsets<core::lattice::D3Q19>&);
template void upload_gather_offsets<core::lattice::D3Q27>(const domain::NeighborOffsets<core::lattice::D3Q27>&);

// ============================================================================
//  DeviceFieldStorage
// ============================================================================

DeviceFieldStorage::DeviceFieldStorage(core::Index num_nodes,
                                       core::Index num_components,
                                       int device_id)
    : num_nodes_(num_nodes), num_components_(num_components), device_id_(device_id)
{
    std::size_t bytes = static_cast<std::size_t>(num_nodes) *
                        static_cast<std::size_t>(num_components) *
                        sizeof(core::real_t);
    OPENCAL_DEBUG("DeviceFieldStorage: allocating ", bytes, " bytes on GPU ", device_id_,
                  " (", num_nodes_, " nodes × ", num_components_, " components)");
    OPENCAL_CUDA_CHECK(cudaSetDevice(device_id_), "DeviceFieldStorage::ctor/cudaSetDevice");
    OPENCAL_CUDA_CHECK(cudaMalloc(&ptr_, bytes), "DeviceFieldStorage::ctor/cudaMalloc");
    OPENCAL_CUDA_CHECK(cudaMemset(ptr_, 0, bytes), "DeviceFieldStorage::ctor/cudaMemset");
    OPENCAL_DEBUG("DeviceFieldStorage: allocated ptr=", static_cast<void*>(ptr_));
}

DeviceFieldStorage::~DeviceFieldStorage() {
    if (ptr_) {
        // Errors in destructor must not throw; log and proceed.
        cudaError_t e1 = cudaSetDevice(device_id_);
        if (e1 != cudaSuccess)
            OPENCAL_WARN("DeviceFieldStorage::dtor cudaSetDevice(", device_id_,
                         ") failed: ", cudaGetErrorString(e1));
        cudaError_t e2 = cudaFree(ptr_);
        if (e2 != cudaSuccess)
            OPENCAL_WARN("DeviceFieldStorage::dtor cudaFree failed: ", cudaGetErrorString(e2));
        OPENCAL_DEBUG("DeviceFieldStorage: freed ptr=", static_cast<void*>(ptr_),
                      " on GPU ", device_id_);
        ptr_ = nullptr;
    }
}

DeviceFieldStorage DeviceFieldStorage::from_host(const domain::FieldStorage& src,
                                                   int device_id,
                                                   cudaStream_t stream) {
    // 设备侧按 num_nodes 作为分量步长，宿主若带填充（align > 1）则逐分量的
    // 起始位置不同，整块 memcpy 会把填充值当成数据。这里拒绝而不是静默搬错。
    ASSERT_ENSURE(src.padded_nodes() == src.num_nodes(),
                  InvalidArgument, "DeviceFieldStorage::from_host",
                  "host storage is padded; the device layout needs one stride");
    const std::size_t bytes =
        static_cast<std::size_t>(src.num_nodes()) *
        static_cast<std::size_t>(src.num_components()) * sizeof(core::real_t);
    OPENCAL_DEBUG("DeviceFieldStorage::from_host: ", bytes,
                  " bytes H→D to GPU ", device_id);
    DeviceFieldStorage dev(src.num_nodes(), src.num_components(), device_id);
    OPENCAL_CUDA_CHECK(cudaSetDevice(device_id), "DeviceFieldStorage::from_host/cudaSetDevice");
    OPENCAL_CUDA_CHECK(
        cudaMemcpyAsync(dev.ptr_, src.data(), bytes,
                        cudaMemcpyHostToDevice, stream),
        "DeviceFieldStorage::from_host/cudaMemcpyAsync");
    return dev;
}

void DeviceFieldStorage::copy_to_host(domain::FieldStorage& dst,
                                       cudaStream_t stream) const {
    ASSERT_ENSURE(dst.padded_nodes() == dst.num_nodes(),
                  InvalidArgument, "DeviceFieldStorage::copy_to_host",
                  "host storage is padded; the device layout needs one stride");
    OPENCAL_DEBUG("DeviceFieldStorage::copy_to_host: ", size_bytes(), " bytes D→H from GPU ", device_id_);
    OPENCAL_CUDA_CHECK(cudaSetDevice(device_id_), "DeviceFieldStorage::copy_to_host/cudaSetDevice");
    OPENCAL_CUDA_CHECK(
        cudaMemcpyAsync(dst.data(), ptr_, size_bytes(),
                        cudaMemcpyDeviceToHost, stream),
        "DeviceFieldStorage::copy_to_host/cudaMemcpyAsync");
}

void DeviceFieldStorage::copy_from_host(const domain::FieldStorage& src,
                                         cudaStream_t stream) {
    // A restart restores a FieldStorage whose layout was validated against the
    // device buffer at compile time; a mismatch here would silently reshape it.
    ASSERT_ENSURE(src.num_nodes() == num_nodes_ &&
                      src.num_components() == num_components_ &&
                      src.padded_nodes() == src.num_nodes(),
                  InvalidArgument, "DeviceFieldStorage::copy_from_host",
                  "host and device layouts differ");
    OPENCAL_DEBUG("DeviceFieldStorage::copy_from_host: ", size_bytes(),
                  " bytes H→D to GPU ", device_id_);
    OPENCAL_CUDA_CHECK(cudaSetDevice(device_id_),
                       "DeviceFieldStorage::copy_from_host/cudaSetDevice");
    OPENCAL_CUDA_CHECK(
        cudaMemcpyAsync(ptr_, src.data(), size_bytes(),
                        cudaMemcpyHostToDevice, stream),
        "DeviceFieldStorage::copy_from_host/cudaMemcpyAsync");
}

void DeviceFieldStorage::copy_from_host(const core::real_t* src,
                                         core::Index num_nodes) {
    ASSERT_ENSURE(src != nullptr && num_nodes == num_nodes_ &&
                      num_components_ == 1,
                  InvalidArgument, "DeviceFieldStorage::copy_from_host",
                  "scalar copy needs one device component of the same length");
    OPENCAL_CUDA_CHECK(cudaSetDevice(device_id_),
                       "DeviceFieldStorage::copy_from_host/cudaSetDevice");
    OPENCAL_CUDA_CHECK(
        cudaMemcpy(ptr_, src, size_bytes(), cudaMemcpyHostToDevice),
        "DeviceFieldStorage::copy_from_host/cudaMemcpy");
}

void DeviceFieldStorage::copy_to_peer(DeviceFieldStorage& dst,
                                       cudaStream_t stream) const {
    OPENCAL_DEBUG("DeviceFieldStorage::copy_to_peer: ", size_bytes(),
                  " bytes GPU", device_id_, "→GPU", dst.device_id_);
    OPENCAL_CUDA_CHECK(
        cudaMemcpyPeerAsync(dst.ptr_, dst.device_id_,
                            ptr_, device_id_,
                            size_bytes(), stream),
        "DeviceFieldStorage::copy_to_peer/cudaMemcpyPeerAsync");
}

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
