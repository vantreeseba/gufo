#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "src/platform/crypto/sha256.hpp"
#include "src/platform/os/prefault.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/hip/host_allocations.hpp"
#include "src/runtime/hip/managed_alloc.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/families/qwen/kernels/ops/gemm.hpp"
#include "src/families/qwen/vision/encoder.hpp"

namespace gufo::models::qwen::vision {
namespace {
using Bf16 = hip_bfloat16;
constexpr unsigned kHidden = 1152;
constexpr unsigned kHeads = 16;
constexpr unsigned kHeadDim = 72;
constexpr unsigned kFfn = 4304;
constexpr unsigned kMergeHidden = kHidden * 4;
constexpr unsigned kPatchDim = 3 * 2 * 16 * 16;
constexpr unsigned kThreads = 256;

void Check(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}
void CheckBlas(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("vision hipBLAS failure: " +
                             std::to_string(status));
  }
}

struct Allocation {
  void* data{nullptr};
  Allocation() = default;
  explicit Allocation(std::size_t bytes) { Check(hipMalloc(&data, bytes)); }
  static Allocation Weight(std::size_t bytes) {
    // Keep the copied weights in the device heap when its reserve permits.
    // Movable managed pages can evict text inference queues even when no
    // image request is using this sidecar.
    Allocation allocation;
    Check(gufo::hip::AllocateDevice(&allocation.data, bytes));
    return allocation;
  }
  ~Allocation() {
    if (data != nullptr)
      (void)hipFree(data);
  }
  Allocation(const Allocation&) = delete;
  Allocation& operator=(const Allocation&) = delete;
  Allocation(Allocation&& other) noexcept
      : data(std::exchange(other.data, nullptr)) {}
  Allocation& operator=(Allocation&& other) noexcept {
    if (this != &other) {
      if (data != nullptr)
        (void)hipFree(data);
      data = std::exchange(other.data, nullptr);
    }
    return *this;
  }
  template<class T>
  T* As() const {
    return static_cast<T*>(data);
  }
};

// Pageable async copies leave the source ranges registered in ROCr's SVM
// cache. Moving those file/heap pages can then evict unrelated text queues
// long after upload. Copy through one bounded, explicitly owned host buffer.
class PinnedUpload {
public:
  explicit PinnedUpload(hipStream_t stream, std::size_t bytes = kBytes)
      : capacity_(std::min(bytes, kBytes)), stream_(stream) {
    Check(allocations_.Allocate(&data_, capacity_));
  }
  PinnedUpload(const PinnedUpload&) = delete;
  PinnedUpload& operator=(const PinnedUpload&) = delete;

  void Copy(void* destination, const void* source, std::size_t bytes) {
    auto* out = static_cast<std::byte*>(destination);
    const auto* in = static_cast<const std::byte*>(source);
    for (std::size_t offset = 0; offset < bytes;) {
      const auto count = std::min(capacity_, bytes - offset);
      std::memcpy(data_, in + offset, count);
      Check(hipMemcpyAsync(out + offset, data_, count, hipMemcpyHostToDevice,
                           stream_));
      // The next CPU copy must not overwrite a buffer still read by the GPU.
      Check(hipStreamSynchronize(stream_));
      offset += count;
    }
  }

private:
  static constexpr std::size_t kBytes = 16ULL << 20;
  gufo::hip::HostAllocations allocations_;
  void* data_{nullptr};
  std::size_t capacity_;
  hipStream_t stream_;
};

__device__ __forceinline__ float Round(float x) {
  return static_cast<float>(Bf16(x));
}

__global__ void Patchify(const std::uint8_t* pixels, Bf16* patches,
                         unsigned width, unsigned grid_width, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kPatchDim)
    return;
  const unsigned patch = i / kPatchDim;
  const unsigned element = i % kPatchDim;
  const unsigned merge = patch / 4;
  const unsigned y = (merge / (grid_width / 2)) * 2 + (patch % 4) / 2;
  const unsigned x = (merge % (grid_width / 2)) * 2 + patch % 2;
  const unsigned channel = element / (2 * 16 * 16);
  const unsigned spatial = element % (16 * 16);
  const unsigned pixel =
      ((y * 16 + spatial / 16) * width + x * 16 + spatial % 16) * 3;
  // Match rescale_and_normalize: multiply by 1/255 then subtract/divide.
  patches[i] = Bf16(
      (static_cast<float>(pixels[pixel + channel]) * (1.0F / 255.0F) - 0.5F) /
      0.5F);
}

__global__ void PatchPosition(float* hidden, const float* bias,
                              const float* positions, unsigned grid_height,
                              unsigned grid_width, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kHidden)
    return;
  const unsigned patch = i / kHidden;
  const unsigned dim = i % kHidden;
  const unsigned merge = patch / 4;
  const unsigned y = (merge / (grid_width / 2)) * 2 + (patch % 4) / 2;
  const unsigned x = (merge % (grid_width / 2)) * 2 + patch % 2;
  const float fy = static_cast<float>(y) * (47.0F / (grid_height - 1));
  const float fx = static_cast<float>(x) * (47.0F / (grid_width - 1));
  const unsigned y0 = min(static_cast<unsigned>(fy), 47U);
  const unsigned x0 = min(static_cast<unsigned>(fx), 47U);
  const unsigned y1 = min(y0 + 1, 47U);
  const unsigned x1 = min(x0 + 1, 47U);
  const float wy = fy - y0;
  const float wx = fx - x0;
  // The reference sums four interpolation products in this order.
  float position =
      positions[(y0 * 48 + x0) * kHidden + dim] * ((1 - wy) * (1 - wx));
  position += positions[(y0 * 48 + x1) * kHidden + dim] * ((1 - wy) * wx);
  position += positions[(y1 * 48 + x0) * kHidden + dim] * (wy * (1 - wx));
  position += positions[(y1 * 48 + x1) * kHidden + dim] * (wy * wx);
  hidden[i] = Round(Round(Round(hidden[i]) + bias[dim]) + Round(position));
}

__global__ void LayerNorm(const float* input, Bf16* output, const float* weight,
                          const float* bias, unsigned width) {
  const unsigned row = blockIdx.x;
  __shared__ float sum[kThreads];
  float value = 0;
  for (unsigned j = threadIdx.x; j < width; j += kThreads)
    value += input[row * width + j];
  sum[threadIdx.x] = value;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      sum[threadIdx.x] += sum[threadIdx.x + stride];
    __syncthreads();
  }
  const float mean = sum[0] / width;
  __syncthreads();
  value = 0;
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    const float centered = input[row * width + j] - mean;
    value += centered * centered;
  }
  sum[threadIdx.x] = value;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      sum[threadIdx.x] += sum[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(sum[0] / width + 1e-6F);
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    output[row * width + j] =
        Bf16((input[row * width + j] - mean) * scale * weight[j] + bias[j]);
  }
}

__global__ void BiasResidual(float* hidden, const float* projection,
                             const float* bias, unsigned size, unsigned width) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size)
    hidden[i] = Round(hidden[i] + Round(projection[i] + bias[i % width]));
}

__global__ void Activate(const float* input, const float* bias, Bf16* output,
                         unsigned size, unsigned width, bool approximate) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size)
    return;
  const float x = Round(input[i] + bias[i % width]);
  const float gelu = approximate
                         ? 0.5F * x *
                               (1.0F + tanhf(0.7978845608028654F *
                                             (x + 0.044715F * x * x * x)))
                         : 0.5F * x * (1.0F + erff(x * 0.7071067811865475F));
  output[i] = Bf16(gelu);
}

// Q and K are head-major rows; V is written transposed (head, dim, token) with
// a token stride padded to whole attention key tiles.
__global__ void QkvRope(const float* input, const float* bias, Bf16* q, Bf16* k,
                        Bf16* v, unsigned count, unsigned grid_width,
                        unsigned value_stride) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kHidden)
    return;
  const unsigned token = i / kHidden;
  const unsigned head = (i % kHidden) / kHeadDim;
  const unsigned d = i % kHeadDim;
  const unsigned pair = d % (kHeadDim / 2);
  const unsigned merge = token / 4;
  const unsigned y = (merge / (grid_width / 2)) * 2 + (token % 4) / 2;
  const unsigned x = (merge % (grid_width / 2)) * 2 + token % 2;
  const unsigned position = pair < kHeadDim / 4 ? y : x;
  const float angle =
      position / powf(10000.0F, static_cast<float>(pair % (kHeadDim / 4)) /
                                    (kHeadDim / 4));
  const float cosine = cosf(angle);
  const float sine = sinf(angle);
  const unsigned first = head * kHeadDim + pair;
  const unsigned base = token * 3 * kHidden;
  const float q0 = Round(input[base + first] + bias[first]);
  const float q1 =
      Round(input[base + first + kHeadDim / 2] + bias[first + kHeadDim / 2]);
  const float k0 = Round(input[base + kHidden + first] + bias[kHidden + first]);
  const float k1 = Round(input[base + kHidden + first + kHeadDim / 2] +
                         bias[kHidden + first + kHeadDim / 2]);
  const unsigned target = (head * count + token) * kHeadDim + d;
  q[target] = Bf16(d < kHeadDim / 2 ? q0 * cosine - q1 * sine
                                    : q1 * cosine + q0 * sine);
  k[target] = Bf16(d < kHeadDim / 2 ? k0 * cosine - k1 * sine
                                    : k1 * cosine + k0 * sine);
  v[(head * kHeadDim + d) * value_stride + token] =
      Bf16(input[base + 2 * kHidden + head * kHeadDim + d] +
           bias[2 * kHidden + head * kHeadDim + d]);
}

constexpr unsigned kFlashQueries = 128;  // 8 waves x 16 queries
constexpr unsigned kFlashKeys = 32;
constexpr unsigned kKeySubtiles = kFlashKeys / 16;
constexpr unsigned kPaddedHeadDim = 80;  // five 16-wide WMMA steps
// LDS row strides in BF16 elements; 16-byte fragment reads stay conflict-free.
constexpr unsigned kKeyStride = 88;
constexpr unsigned kValueStride = kFlashKeys + 8;

using Fragment = __attribute__((ext_vector_type(16))) unsigned short;
using Accumulator = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ Fragment LoadFragment(const std::uint16_t* x) {
  union {
    Fragment fragment;
    uint4 words[2];
  } value;
  value.words[0] = *reinterpret_cast<const uint4*>(x);
  value.words[1] = *reinterpret_cast<const uint4*>(x + 8);
  return value.fragment;
}

// Round-to-nearest-even to BF16 as three integer operations. Identical to
// hip_bfloat16 for every non-NaN input and for the canonical NaN, the only NaN
// arithmetic produces; its exec-mask branches dominated the softmax loop.
__device__ __forceinline__ std::uint32_t Bf16RoundBits(float x) {
  const std::uint32_t bits = __float_as_uint(x);
  return (bits + 0x7fffU + ((bits >> 16) & 1U)) & 0xffff0000U;
}

__device__ __forceinline__ float RoundFast(float x) {
  return __uint_as_float(Bf16RoundBits(x));
}

__device__ __forceinline__ std::uint16_t Bf16Bits(float x) {
  return Bf16RoundBits(x) >> 16;
}

// Full image attention without materializing scores, in two sweeps over the
// keys: the first finds each row's maximum and exponential sum, the second
// forms the normalized probabilities and the value product. Rounding follows
// the reference: BF16 product, BF16 scaled score, FP32 softmax normalized
// before its BF16 narrowing, BF16 output. Scores are computed transposed
// (keys x queries) so each lane owns one query, and its row statistics need
// one exchange with the other half-wave.
__launch_bounds__(256) __global__
    void FlashAttention(const std::uint16_t* q, const std::uint16_t* k,
                        const std::uint16_t* v, Bf16* output, unsigned count,
                        unsigned value_stride) {
  // Two tile buffers: the next tile is written while the current one is read.
  __shared__ std::uint16_t keys[2][kFlashKeys][kKeyStride];
  __shared__ std::uint16_t values[2][kPaddedHeadDim][kValueStride];
  const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const unsigned half = lane / 16, head = blockIdx.y;
  const unsigned query = blockIdx.x * kFlashQueries + wave * 16 + lane % 16;
  q += std::size_t{head} * count * kHeadDim;
  k += std::size_t{head} * count * kHeadDim;
  v += std::size_t{head} * kHeadDim * value_stride;

  // Padding columns and rows stay zero; tiles only overwrite real elements.
  for (unsigned i = threadIdx.x; i < 2 * kFlashKeys * kKeyStride; i += 256)
    (&keys[0][0][0])[i] = 0;
  for (unsigned i = threadIdx.x; i < 2 * kPaddedHeadDim * kValueStride;
       i += 256)
    (&values[0][0][0])[i] = 0;

  // Each thread moves at most two 16-byte words of each tile.
  constexpr unsigned kKeyWords = kFlashKeys * 9;
  constexpr unsigned kValueWords = kHeadDim * (kFlashKeys / 8);
  static_assert(kKeyWords <= 512 && kValueWords <= 512);
  uint4 key_words[2], value_words[2];
  const auto fetch = [&](unsigned base, bool with_values) {
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
      const unsigned i = threadIdx.x + j * 256;
      key_words[j] = uint4{};
      value_words[j] = uint4{};
      if (i < kKeyWords && base + i / 9 < count)
        key_words[j] = *reinterpret_cast<const uint4*>(
            k + std::size_t{base + i / 9} * kHeadDim + (i % 9) * 8);
      if (with_values && i < kValueWords)
        value_words[j] = *reinterpret_cast<const uint4*>(
            v + std::size_t{i / (kFlashKeys / 8)} * value_stride + base +
            (i % (kFlashKeys / 8)) * 8);
    }
  };
  const auto store = [&](unsigned buffer, bool with_values) {
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
      const unsigned i = threadIdx.x + j * 256;
      if (i < kKeyWords)
        *reinterpret_cast<uint4*>(&keys[buffer][i / 9][(i % 9) * 8]) =
            key_words[j];
      if (with_values && i < kValueWords)
        *reinterpret_cast<uint4*>(
            &values[buffer][i / (kFlashKeys / 8)]
                   [(i % (kFlashKeys / 8)) * 8]) = value_words[j];
    }
  };

  Fragment query_fragment[5];
#pragma unroll
  for (unsigned c = 0; c < 5; ++c) {
    query_fragment[c] = Fragment{};
    if (query < count) {
      const auto* row = q + std::size_t{query} * kHeadDim + c * 16;
      if (c < 4) {
        query_fragment[c] = LoadFragment(row);
      } else {
        union {
          Fragment fragment;
          uint4 words[2];
        } value{};
        value.words[0] = *reinterpret_cast<const uint4*>(row);
        query_fragment[c] = value.fragment;
      }
    }
  }

  // Scaled, masked scores of one key tile; lane holds keys 2i + half of each
  // 16-key subtile for its query.
  const auto tile_scores = [&](unsigned buffer, unsigned base,
                               Accumulator(&scores)[kKeySubtiles]) {
#pragma unroll
    for (unsigned sub = 0; sub < kKeySubtiles; ++sub) {
      scores[sub] = Accumulator{};
#pragma unroll
      for (unsigned c = 0; c < 5; ++c)
        scores[sub] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            LoadFragment(&keys[buffer][sub * 16 + lane % 16][c * 16]),
            query_fragment[c], scores[sub]);
      // Without a fence every subtile's key fragments are hoisted at once,
      // which exhausts the register file.
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned key = base + sub * 16 + 2 * i + half;
        scores[sub][i] =
            key < count
                ? RoundFast(RoundFast(scores[sub][i]) * 0.1178511301977579F)
                : -INFINITY;
      }
    }
  };

  // The next tile's loads are in flight while the current one computes.
  // Every wave has finished with the other buffer at the previous barrier.
  const auto sweep = [&](bool with_values, auto&& consume) {
    __syncthreads();
    fetch(0, with_values);
    store(0, with_values);
    __syncthreads();
    unsigned buffer = 0;
    for (unsigned base = 0; base < count; base += kFlashKeys) {
      const bool more = base + kFlashKeys < count;
      if (more)
        fetch(base + kFlashKeys, with_values);
      Accumulator scores[kKeySubtiles];
      tile_scores(buffer, base, scores);
      consume(buffer, scores);
      if (more)
        store(buffer ^ 1, with_values);
      __syncthreads();
      buffer ^= 1;
    }
  };

  float maximum = -INFINITY, sum = 0;
  sweep(false, [&](unsigned, Accumulator(&scores)[kKeySubtiles]) {
    float tile_maximum = -INFINITY;
#pragma unroll
    for (unsigned sub = 0; sub < kKeySubtiles; ++sub)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        tile_maximum = fmaxf(tile_maximum, scores[sub][i]);
    tile_maximum = fmaxf(tile_maximum, __shfl_xor(tile_maximum, 16));
    const float next = fmaxf(maximum, tile_maximum);
    float tile_sum = 0;
#pragma unroll
    for (unsigned sub = 0; sub < kKeySubtiles; ++sub)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        tile_sum += __expf(scores[sub][i] - next);
    tile_sum += __shfl_xor(tile_sum, 16);
    sum = sum * __expf(maximum - next) + tile_sum;
    maximum = next;
  });

  const float inverse = 1.0F / sum;
  Accumulator out[5] = {};
  sweep(true, [&](unsigned buffer, Accumulator(&scores)[kKeySubtiles]) {
#pragma unroll
    for (unsigned sub = 0; sub < kKeySubtiles; ++sub) {
      // This lane holds keys 2i + half; the other half-wave holds the rest.
      // Both halves build the same 16-key fragment.
      Fragment probabilities;
#pragma unroll
      for (unsigned i = 0; i < 8; i += 2) {
        const unsigned own =
            Bf16Bits(__expf(scores[sub][i] - maximum) * inverse) |
            (unsigned{Bf16Bits(__expf(scores[sub][i + 1] - maximum) *
                                inverse)}
             << 16);
        const unsigned other = __shfl_xor(own, 16);
        const unsigned even = half ? other : own;
        const unsigned odd = half ? own : other;
        probabilities[2 * i] = even & 0xffff;
        probabilities[2 * i + 1] = odd & 0xffff;
        probabilities[2 * i + 2] = even >> 16;
        probabilities[2 * i + 3] = odd >> 16;
      }
#pragma unroll
      for (unsigned t = 0; t < 5; ++t)
        out[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            LoadFragment(&values[buffer][t * 16 + lane % 16][sub * 16]),
            probabilities, out[t]);
      __builtin_amdgcn_sched_barrier(0);
    }
  });
  if (query >= count)
    return;
#pragma unroll
  for (unsigned t = 0; t < 5; ++t)
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const unsigned d = t * 16 + 2 * i + half;
      if (d < kHeadDim)
        output[std::size_t{query} * kHidden + head * kHeadDim + d] =
            Bf16(out[t][i]);
    }
}

__global__ void Finish(float* output, const float* bias, unsigned size,
                       unsigned width) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size)
    output[i] = Round(output[i] + bias[i % width]);
}

std::uint16_t ToBf16(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return static_cast<std::uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

float FromF16(std::uint16_t half) {
  const std::uint32_t sign = std::uint32_t{half & 0x8000U} << 16;
  std::uint32_t exponent = (half >> 10) & 0x1f;
  std::uint32_t mantissa = half & 0x3ff;
  if (exponent == 0x1f)
    return std::bit_cast<float>(sign | 0x7f800000U | (mantissa << 13));
  if (exponent == 0) {
    if (mantissa == 0)
      return std::bit_cast<float>(sign);
    // Normalize the subnormal into a float exponent.
    exponent = 113;
    while ((mantissa & 0x400) == 0) {
      mantissa <<= 1;
      --exponent;
    }
    mantissa &= 0x3ff;
    return std::bit_cast<float>(sign | (exponent << 23) | (mantissa << 13));
  }
  return std::bit_cast<float>(sign | ((exponent + 112) << 23) |
                              (mantissa << 13));
}

// Matrices are stored as BF16 or F16; patch embeddings as F32 or F16.
bool IsMatrixType(core::GgmlType type) {
  return type == core::GgmlType::kBF16 || type == core::GgmlType::kF16;
}
}  // namespace

struct Encoder::Impl {
  std::unique_ptr<core::GgufReader> reader;
  std::uint32_t output_width;
  std::string identity;
  std::once_flag identity_once;
  std::atomic<std::size_t> resident_bytes{0};
  std::unordered_map<std::string, Allocation> weights;
  hipStream_t stream{nullptr};
  hipblasHandle_t blas{nullptr};
  std::unique_ptr<gufo::hip::HipblasLtGemm> lt;
  bool uploaded{false};

  Impl(const std::filesystem::path& path, std::uint32_t width)
      : output_width(width) {
    std::string error;
    reader = core::GgufReader::OpenFile(path, &error);
    if (!reader)
      throw std::invalid_argument(error);
    const auto expect = [&](std::string_view key, std::uint64_t value) {
      if (reader->GetMetadataUint64(key) != value) {
        throw std::invalid_argument("incompatible Qwen vision metadata: " +
                                    std::string(key));
      }
    };
    expect("clip.vision.projection_dim", width);
    expect("clip.vision.patch_size", 16);
    expect("clip.vision.embedding_length", kHidden);
    expect("clip.vision.feed_forward_length", kFfn);
    expect("clip.vision.block_count", 27);
    expect("clip.vision.attention.head_count", kHeads);
    expect("clip.vision.spatial_merge_size", 2);
    expect("clip.vision.image_size", 768);
    if ((width != 5120 && width != 2560 && width != 2048) ||
        reader->GetMetadataString("general.architecture") != "clip" ||
        reader->GetMetadataString("general.type") != "mmproj" ||
        reader->GetMetadataBool("clip.has_vision_encoder") != true ||
        reader->GetMetadataBool("clip.use_gelu") != true ||
        reader->GetMetadataFloat32(
            "clip.vision.attention.layer_norm_epsilon") != 1e-6F) {
      throw std::invalid_argument(
          "vision sidecar does not match the Qwen model");
    }
    for (const auto key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
      const auto* value = reader->FindMetadata(key);
      const auto* array =
          value ? std::get_if<std::vector<double>>(&value->value) : nullptr;
      if (!array || *array != std::vector<double>{0.5, 0.5, 0.5}) {
        throw std::invalid_argument("unsupported Qwen image normalization");
      }
    }
    const auto* deepstack_value =
        reader->FindMetadata("clip.vision.is_deepstack_layers");
    const auto* deepstack =
        deepstack_value
            ? std::get_if<std::vector<std::uint64_t>>(&deepstack_value->value)
            : nullptr;
    if (!deepstack || deepstack->size() != 27 ||
        std::any_of(deepstack->begin(), deepstack->end(),
                    [](auto enabled) { return enabled != 0; })) {
      throw std::invalid_argument(
          "Qwen3.8 vision requires a final-layer-only merger");
    }
    if (reader->GetMetadataString("clip.projector_type") != "qwen3vl_merger") {
      throw std::invalid_argument("unsupported Qwen vision projector");
    }
    // F16 sidecars convert to BF16 on upload. Qwen publishes BF16 weights, so
    // an F16 export of them converts back exactly.
    enum class Kind { kF32, kMatrix, kPatch };
    const auto require = [&](const std::string& name,
                             std::initializer_list<std::uint64_t> shape,
                             Kind kind) {
      const auto* tensor = reader->FindTensor(name);
      const bool typed =
          tensor != nullptr &&
          (kind == Kind::kMatrix  ? IsMatrixType(tensor->type)
           : kind == Kind::kPatch ? tensor->type == core::GgmlType::kF32 ||
                                        tensor->type == core::GgmlType::kF16
                                  : tensor->type == core::GgmlType::kF32);
      if (!typed || tensor->dimensions != std::vector<std::uint64_t>(shape)) {
        throw std::invalid_argument("invalid Qwen vision tensor: " + name);
      }
      const auto bytes = tensor->ElementCount() *
                         (tensor->type == core::GgmlType::kF32 ? 4 : 2);
      const auto address = reinterpret_cast<std::uintptr_t>(tensor->data);
      const bool mapped = std::any_of(
          reader->GetMappedRegions().begin(), reader->GetMappedRegions().end(),
          [&](const auto& region) {
            const auto begin = reinterpret_cast<std::uintptr_t>(region.data);
            return address >= begin && address - begin <= region.size &&
                   bytes <= region.size - (address - begin);
          });
      if (!mapped)
        throw std::invalid_argument("truncated Qwen vision tensor: " + name);
    };
    for (unsigned layer = 0; layer < 27; ++layer) {
      const auto prefix = "v.blk." + std::to_string(layer) + ".";
      for (const auto* norm : {"ln1", "ln2"}) {
        require(prefix + norm + ".weight", {kHidden}, Kind::kF32);
        require(prefix + norm + ".bias", {kHidden}, Kind::kF32);
      }
      for (const auto& [name, in, out] :
           std::array{std::tuple{"attn_qkv", kHidden, 3 * kHidden},
                      std::tuple{"attn_out", kHidden, kHidden},
                      std::tuple{"ffn_up", kHidden, kFfn},
                      std::tuple{"ffn_down", kFfn, kHidden}}) {
        require(prefix + name + ".weight", {in, out}, Kind::kMatrix);
        require(prefix + name + ".bias", {out}, Kind::kF32);
      }
    }
    require("v.patch_embd.weight", {16, 16, 3, kHidden}, Kind::kPatch);
    require("v.patch_embd.weight.1", {16, 16, 3, kHidden}, Kind::kPatch);
    require("v.patch_embd.bias", {kHidden}, Kind::kF32);
    require("v.position_embd.weight", {kHidden, 2304}, Kind::kF32);
    require("v.post_ln.weight", {kHidden}, Kind::kF32);
    require("v.post_ln.bias", {kHidden}, Kind::kF32);
    require("mm.0.weight", {kMergeHidden, kMergeHidden}, Kind::kMatrix);
    require("mm.0.bias", {kMergeHidden}, Kind::kF32);
    require("mm.2.weight", {kMergeHidden, width}, Kind::kMatrix);
    require("mm.2.bias", {width}, Kind::kF32);
    if (reader->GetTensorCount() != 334) {
      throw std::invalid_argument(
          "unexpected tensors in Qwen vision projector");
    }
  }

  ~Impl() {
    if (stream != nullptr)
      (void)hipStreamSynchronize(stream);
    lt.reset();
    weights.clear();
    if (blas != nullptr)
      (void)hipblasDestroy(blas);
    if (stream != nullptr)
      (void)hipStreamDestroy(stream);
  }

  void Upload() {
    if (uploaded)
      return;
    if (stream == nullptr)
      Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    Check(hipStreamSynchronize(stream));
    weights.clear();
    resident_bytes.store(0);
    std::size_t bytes_uploaded = 0;
    if (blas == nullptr)
      CheckBlas(hipblasCreate(&blas));
    CheckBlas(hipblasSetStream(blas, stream));
    lt = std::make_unique<gufo::hip::HipblasLtGemm>(
        gufo::hip::HipblasLtGemmOptions{.ignore_environment = true});
    PinnedUpload upload(stream);
    for (const auto& tensor : reader->GetTensors()) {
      if (tensor.name == "v.patch_embd.weight" ||
          tensor.name == "v.patch_embd.weight.1")
        continue;
      const std::size_t bytes =
          tensor.ElementCount() * (tensor.type == core::GgmlType::kF32 ? 4 : 2);
      Allocation buffer = Allocation::Weight(bytes);
      bytes_uploaded += bytes;
      if (tensor.type == core::GgmlType::kF16) {
        const auto* half = static_cast<const std::uint16_t*>(tensor.data);
        std::vector<std::uint16_t> converted(tensor.ElementCount());
        for (std::size_t i = 0; i < converted.size(); ++i)
          converted[i] = ToBf16(FromF16(half[i]));
        upload.Copy(buffer.data, converted.data(), bytes);
      } else {
        upload.Copy(buffer.data, tensor.data, bytes);
      }
      weights.emplace(tensor.name, std::move(buffer));
    }
    const auto patch_values = [&](const char* name) {
      const auto* tensor = reader->FindTensor(name);
      std::vector<float> values(tensor->ElementCount());
      if (tensor->type == core::GgmlType::kF16) {
        const auto* half = static_cast<const std::uint16_t*>(tensor->data);
        for (std::size_t i = 0; i < values.size(); ++i)
          values[i] = FromF16(half[i]);
      } else {
        std::memcpy(values.data(), tensor->data, values.size() * sizeof(float));
      }
      return values;
    };
    const auto first_values = patch_values("v.patch_embd.weight");
    const auto second_values = patch_values("v.patch_embd.weight.1");
    const float* first = first_values.data();
    const float* second = second_values.data();
    std::vector<std::uint16_t> patch(kHidden * kPatchDim);
    for (unsigned h = 0; h < kHidden; ++h) {
      for (unsigned c = 0; c < 3; ++c) {
        for (unsigned t = 0; t < 2; ++t) {
          for (unsigned p = 0; p < 256; ++p) {
            patch[h * kPatchDim + (c * 2 + t) * 256 + p] =
                ToBf16((t == 0 ? first : second)[(h * 3 + c) * 256 + p]);
          }
        }
      }
    }
    Allocation buffer =
        Allocation::Weight(patch.size() * sizeof(std::uint16_t));
    upload.Copy(buffer.data, patch.data(),
                patch.size() * sizeof(std::uint16_t));
    weights.emplace("patch", std::move(buffer));
    Check(hipStreamSynchronize(stream));
    for (const auto& region : reader->GetMappedRegions()) {
      platform::ReleaseMappedPages(region.data, region.size);
    }
    resident_bytes.store(bytes_uploaded + patch.size() * sizeof(std::uint16_t));
    uploaded = true;
  }

  const float* FloatWeight(const std::string& name) const {
    return weights.at(name).As<float>();
  }
  void Gemm(const std::string& weight, const Bf16* input, float* output,
            unsigned rows, unsigned out, unsigned in) {
    const auto* w = weights.at(weight).data;
    if (lt->RunBf16(w, input, output, rows, out, in, stream))
      return;
    constexpr float alpha = 1, beta = 0;
    CheckBlas(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in,
                            &alpha, w, HIP_R_16BF, in, input, HIP_R_16BF, in,
                            &beta, output, HIP_R_32F, out, HIPBLAS_COMPUTE_32F,
                            HIPBLAS_GEMM_DEFAULT));
  }
};

Encoder::Encoder(const std::filesystem::path& path, std::uint32_t width)
    : impl_(std::make_unique<Impl>(path, width)) {}
Encoder::~Encoder() = default;
std::shared_ptr<Encoder> Encoder::Open(const std::filesystem::path& target,
                                       const std::filesystem::path& sidecar,
                                       std::uint32_t width) {
  if (!sidecar.empty())
    return std::make_shared<Encoder>(sidecar, width);
  auto directory = target.parent_path();
  for (unsigned level = 0; level < 2; ++level) {
    for (const auto* name : {"mmproj-BF16.gguf", "mmproj-F16.gguf"}) {
      const auto path = directory / name;
      if (std::filesystem::is_regular_file(path))
        return std::make_shared<Encoder>(path, width);
    }
    directory = directory.parent_path();
  }
  return {};
}
std::uint32_t Encoder::TargetWidth(const core::GgufReader& target) {
  const auto architecture = target.GetMetadataString("general.architecture");
  if (!architecture)
    return 0;
  const auto width = target.GetMetadataUint64(std::string(*architecture) +
                                              ".embedding_length");
  if (*architecture == "qwen35" && width == 5120)
    return 5120;  // Qwen3.8-27B
  if (*architecture == "qwen35moe" && width == 2048)
    return 2048;  // Qwen3.6-35B-A3B
  return 0;
}
const std::string& Encoder::identity() const {
  std::call_once(impl_->identity_once, [&] {
    // Hash the complete projector once. The hasher uses the CPU's SHA
    // instructions, avoiding seconds of scalar hashing on the first image.
    crypto::Sha256Hasher hash;
    for (const auto& region : impl_->reader->GetMappedRegions()) {
      hash.Update(std::span(static_cast<const std::uint8_t*>(region.data),
                            region.size));
    }
    if (impl_->resident_bytes.load() != 0) {
      for (const auto& region : impl_->reader->GetMappedRegions()) {
        platform::ReleaseMappedPages(region.data, region.size);
      }
    }
    impl_->identity = hash.FinishHex();
  });
  return impl_->identity;
}
std::size_t Encoder::ResidentBytes() const noexcept {
  return impl_->resident_bytes.load();
}
void Encoder::Upload() {
  impl_->Upload();
}
Encoder::Embedding::~Embedding() {
  if (data_ != nullptr)
    (void)hipFree(data_);
}

std::shared_ptr<const Encoder::Embedding> Encoder::Encode(
    const core::Image& image, const Observer& observer,
    const CancellationCheck& is_cancelled) {
  const auto check_cancelled = [&] {
    if (is_cancelled && is_cancelled())
      throw std::runtime_error("vision encoding cancelled");
  };
  check_cancelled();
  if (image.width == 0 || image.height == 0 || image.width % 32 != 0 ||
      image.height % 32 != 0 ||
      std::uint64_t{image.width} * image.height > 16777216 ||
      image.pixels.size() != std::size_t{image.width} * image.height * 3) {
    throw std::invalid_argument("vision encoder requires a resized RGB32 grid");
  }
  impl_->Upload();
  const auto stream = impl_->stream;
  const unsigned count = (image.width / 16) * (image.height / 16);
  const unsigned merged = count / 4;
  Allocation pixels(image.pixels.size());
  Allocation hidden(std::size_t{count} * kHidden * sizeof(float));
  Allocation work(std::size_t{count} * std::max(kFfn, 3 * kHidden) *
                  sizeof(float));
  Allocation normalized(std::size_t{count} * std::max(kFfn, kPatchDim) *
                        sizeof(Bf16));
  // V is stored transposed with whole key tiles; the zero tail keeps masked
  // keys out of the value product.
  const unsigned value_stride =
      (count + kFlashKeys - 1) / kFlashKeys * kFlashKeys;
  Allocation qkv((std::size_t{2} * count + value_stride) * kHidden *
                 sizeof(Bf16));
  Allocation attention(std::size_t{count} * kHidden * sizeof(Bf16));
  {
    // The input image can outlive encoding as part of a cached prompt.
    // Do not leave its pageable vector in ROCr's implicit SVM copy cache.
    PinnedUpload upload(stream, image.pixels.size());
    upload.Copy(pixels.data, image.pixels.data(), image.pixels.size());
  }
  Patchify<<<(count * kPatchDim + kThreads - 1) / kThreads, kThreads, 0,
             stream>>>(pixels.As<std::uint8_t>(), normalized.As<Bf16>(),
                       image.width, image.width / 16, count);
  impl_->Gemm("patch", normalized.As<Bf16>(), hidden.As<float>(), count,
              kHidden, kPatchDim);
  PatchPosition<<<(count * kHidden + kThreads - 1) / kThreads, kThreads, 0,
                  stream>>>(hidden.As<float>(),
                            impl_->FloatWeight("v.patch_embd.bias"),
                            impl_->FloatWeight("v.position_embd.weight"),
                            image.height / 16, image.width / 16, count);
  const auto observe = [&](const std::string& stage, const float* data,
                           std::size_t size) {
    if (!observer)
      return;
    std::vector<float> copy(size);
    Check(hipMemcpyAsync(copy.data(), data, size * sizeof(float),
                         hipMemcpyDeviceToHost, stream));
    Check(hipStreamSynchronize(stream));
    observer(stage, copy);
  };
  observe("patch", hidden.As<float>(), std::size_t{count} * kHidden);
  for (unsigned layer = 0; layer < 27; ++layer) {
    check_cancelled();
    const auto prefix = "v.blk." + std::to_string(layer) + ".";
    LayerNorm<<<count, kThreads, 0, stream>>>(
        hidden.As<float>(), normalized.As<Bf16>(),
        impl_->FloatWeight(prefix + "ln1.weight"),
        impl_->FloatWeight(prefix + "ln1.bias"), kHidden);
    impl_->Gemm(prefix + "attn_qkv.weight", normalized.As<Bf16>(),
                work.As<float>(), count, 3 * kHidden, kHidden);
    auto* q = qkv.As<Bf16>();
    auto* k = q + std::size_t{count} * kHidden;
    auto* v = k + std::size_t{count} * kHidden;
    if (layer == 0)
      Check(hipMemsetAsync(v, 0, std::size_t{value_stride} * kHidden *
                                     sizeof(Bf16), stream));
    QkvRope<<<(count * kHidden + kThreads - 1) / kThreads, kThreads, 0,
              stream>>>(work.As<float>(),
                        impl_->FloatWeight(prefix + "attn_qkv.bias"), q, k, v,
                        count, image.width / 16, value_stride);
    FlashAttention<<<dim3((count + kFlashQueries - 1) / kFlashQueries, kHeads),
                     256, 0, stream>>>(
        reinterpret_cast<const std::uint16_t*>(q),
        reinterpret_cast<const std::uint16_t*>(k),
        reinterpret_cast<const std::uint16_t*>(v), attention.As<Bf16>(), count,
        value_stride);
    impl_->Gemm(prefix + "attn_out.weight", attention.As<Bf16>(),
                work.As<float>(), count, kHidden, kHidden);
    BiasResidual<<<(count * kHidden + kThreads - 1) / kThreads, kThreads, 0,
                   stream>>>(hidden.As<float>(), work.As<float>(),
                             impl_->FloatWeight(prefix + "attn_out.bias"),
                             count * kHidden, kHidden);
    LayerNorm<<<count, kThreads, 0, stream>>>(
        hidden.As<float>(), normalized.As<Bf16>(),
        impl_->FloatWeight(prefix + "ln2.weight"),
        impl_->FloatWeight(prefix + "ln2.bias"), kHidden);
    impl_->Gemm(prefix + "ffn_up.weight", normalized.As<Bf16>(),
                work.As<float>(), count, kFfn, kHidden);
    Activate<<<(count * kFfn + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        work.As<float>(), impl_->FloatWeight(prefix + "ffn_up.bias"),
        normalized.As<Bf16>(), count * kFfn, kFfn, true);
    impl_->Gemm(prefix + "ffn_down.weight", normalized.As<Bf16>(),
                work.As<float>(), count, kHidden, kFfn);
    BiasResidual<<<(count * kHidden + kThreads - 1) / kThreads, kThreads, 0,
                   stream>>>(hidden.As<float>(), work.As<float>(),
                             impl_->FloatWeight(prefix + "ffn_down.bias"),
                             count * kHidden, kHidden);
    observe("layer" + std::to_string(layer), hidden.As<float>(),
            std::size_t{count} * kHidden);
  }
  LayerNorm<<<count, kThreads, 0, stream>>>(
      hidden.As<float>(), normalized.As<Bf16>(),
      impl_->FloatWeight("v.post_ln.weight"),
      impl_->FloatWeight("v.post_ln.bias"), kHidden);
  impl_->Gemm("mm.0.weight", normalized.As<Bf16>(), work.As<float>(), merged,
              kMergeHidden, kMergeHidden);
  Activate<<<(merged * kMergeHidden + kThreads - 1) / kThreads, kThreads, 0,
             stream>>>(work.As<float>(), impl_->FloatWeight("mm.0.bias"),
                       normalized.As<Bf16>(), merged * kMergeHidden,
                       kMergeHidden, false);
  auto embedding = std::shared_ptr<Embedding>(new Embedding);
  embedding->rows_ = merged;
  embedding->width_ = impl_->output_width;
  Check(hipMalloc(&embedding->data_,
                  std::size_t{merged} * embedding->width_ * sizeof(float)));
  impl_->Gemm("mm.2.weight", normalized.As<Bf16>(), embedding->data_, merged,
              embedding->width_, kMergeHidden);
  Finish<<<(merged * embedding->width_ + kThreads - 1) / kThreads, kThreads, 0,
           stream>>>(embedding->data_, impl_->FloatWeight("mm.2.bias"),
                     merged * embedding->width_, embedding->width_);
  Check(hipGetLastError());
  Check(hipStreamSynchronize(stream));
  check_cancelled();
  observe("embedding", embedding->data_,
          std::size_t{merged} * embedding->width_);
  return embedding;
}

void PrepareForServing(const std::shared_ptr<Encoder>& encoder) {
  if (!encoder)
    return;
  using Clock = std::chrono::steady_clock;
  const auto started = Clock::now();
  (void)encoder->identity();
  const auto hashed = Clock::now();
  try {
    encoder->Upload();
  } catch (const std::exception& e) {
    throw std::runtime_error(
        std::string("could not upload the Qwen vision sidecar: ") + e.what());
  }
  const auto uploaded = Clock::now();
  std::size_t heap_free = 0, heap_total = 0;
  (void)hipMemGetInfo(&heap_free, &heap_total);
  using Milliseconds = std::chrono::duration<double, std::milli>;
  server::Logger::Info(
      "loader",
      "event=vision_prepared resident_bytes=" +
          std::to_string(encoder->ResidentBytes()) + " identity_ms=" +
          std::to_string(Milliseconds(hashed - started).count()) +
          " upload_ms=" +
          std::to_string(Milliseconds(uploaded - hashed).count()) +
          " device_heap_free_bytes=" + std::to_string(heap_free) + " " +
          server::Logger::MemoryStatus());
}
}  // namespace gufo::models::qwen::vision
