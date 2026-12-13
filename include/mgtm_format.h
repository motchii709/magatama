#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define MGTM_HD __host__ __device__
#else
#define MGTM_HD
#endif

namespace mgtm {

inline constexpr char     MGTM_MAGIC[8]         = {'M', 'G', 'T', 'M', '\0', '\0', '\0', '\0'};
// Versioning policy (Issue #100):
// - v1 layout is frozen (256 B header, 128 B tensor descriptors, 128 B alignment).
// - Backward-compatible extensions use reserved flags / JSON metadata; incompatible
//   wire changes must bump MGTM_FORMAT_VERSION and allocate new MgtmDtype IDs (>= 20).
inline constexpr uint32_t MGTM_FORMAT_VERSION   = 1u;
inline constexpr uint32_t MGTM_HEADER_SIZE      = 256u;
inline constexpr uint32_t MGTM_TENSOR_DESC_SIZE = 128u;
inline constexpr uint64_t MGTM_ALIGN_BYTES      = 128ull;
inline constexpr uint32_t MGTM_MAX_NDIM         = 4u;

enum class MgtmDtype : uint16_t {
    FP32    = 0,
    FP16    = 1,
    BF16    = 2,
    Q8_0    = 3,   // G=32,  SoA: int8[32*ng] + fp16[ng] (8.5 bpw, Host embed_tokens)
    Q2_DP4A = 10,  // sm_61+ __dp4a odd-grid (2q-3),  G=64,  SoA: u32[4*ng]  + fp16[ng] (2.25 bpw)
    Q3_DP4A = 11,  // sm_61+ __dp4a odd-grid (2q-7),  G=128, SoA: ql u32[8*ng] + qh u16[8*ng] + fp16[ng] (3.125 bpw)
    Q4_DP4A = 12,  // sm_61+ __dp4a odd-grid (2q-15), G=128, SoA: u32[16*ng] + fp16[ng] (4.125 bpw)
    // Legacy source-compatibility aliases for Q*_DP4A (identical wire encoding, not distinct dtypes)
    Q2_SM75 = Q2_DP4A,
    Q3_SM75 = Q3_DP4A,
    Q4_SM75 = Q4_DP4A,
};

enum class MgtmLocation : uint8_t {
    DEVICE_VRAM = 0,
    HOST_PINNED = 1,
};

enum class MgtmTensorRole : uint16_t {
    BODY         = 0,
    EMBED_TOKENS = 1,
    LM_HEAD      = 2,
    MTP_HEAD     = 3,
    NORM_OR_BIAS = 4,
    SSM_PARAM    = 5,
};

enum MgtmHeaderFlags : uint32_t {
    MGTM_FLAG_NONE               = 0u,
    MGTM_FLAG_HAS_MTP            = 1u << 0,
    MGTM_FLAG_HAS_HOST_EMBED     = 1u << 1,
    MGTM_FLAG_VISION_EXCLUDED    = 1u << 2,
    MGTM_FLAG_HAS_TENSOR_SHA256  = 1u << 3,
    MGTM_FLAG_GSQ_RCO_CALIBRATED = 1u << 4,
};

enum MgtmTensorFlags : uint32_t {
    MGTM_TFLAG_NONE            = 0u,
    MGTM_TFLAG_ROW_MAJOR       = 1u << 0,
    MGTM_TFLAG_HAS_SHA256      = 1u << 1,
    MGTM_TFLAG_GSQ_RCO_APPLIED = 1u << 2,
};

struct MgtmHeader {
    char     magic[8];
    uint32_t format_version;
    uint32_t header_size;
    uint32_t flags;
    uint32_t tensor_count;
    uint64_t file_size;
    uint64_t metadata_offset;
    uint64_t metadata_size;
    uint64_t tensor_dir_offset;
    uint64_t tensor_dir_size;
    uint64_t string_table_offset;
    uint64_t string_table_size;
    uint64_t vram_data_offset;
    uint64_t vram_data_size;
    uint64_t host_data_offset;
    uint64_t host_data_size;
    uint8_t  header_meta_sha256[32];
    uint8_t  file_sha256[32];
    uint8_t  reserved[80];
};

static_assert(sizeof(MgtmHeader) == 256, "MgtmHeader must be 256 bytes");
static_assert(offsetof(MgtmHeader, header_meta_sha256) == 112, "header_meta_sha256 offset");
static_assert(offsetof(MgtmHeader, file_sha256) == 144, "file_sha256 offset");

struct MgtmTensorDesc {
    uint32_t name_offset;
    uint32_t name_length;
    uint16_t dtype;
    uint8_t  ndim;
    uint8_t  location;
    uint16_t role;
    uint16_t group_size;
    uint32_t tensor_flags;
    int32_t  layer_index;
    uint64_t shape[4];
    uint64_t data_offset;
    uint64_t data_bytes;
    uint64_t padded_bytes;
    uint8_t  sha256[32];
    uint8_t  reserved[16];
};

static_assert(sizeof(MgtmTensorDesc) == 128, "MgtmTensorDesc must be 128 bytes");
static_assert(offsetof(MgtmTensorDesc, sha256) == 80, "sha256 offset");

MGTM_HD inline constexpr uint64_t align_up(uint64_t value, uint64_t alignment = MGTM_ALIGN_BYTES) {
    return (value + alignment - 1ull) & ~(alignment - 1ull);
}

MGTM_HD inline constexpr uint16_t dtype_group_size(MgtmDtype dtype) {
    switch (dtype) {
        case MgtmDtype::Q8_0:    return 32u;
        case MgtmDtype::Q2_DP4A: return 64u;
        case MgtmDtype::Q3_DP4A: return 128u;
        case MgtmDtype::Q4_DP4A: return 128u;
        default:                 return 0u;
    }
}

MGTM_HD inline constexpr uint64_t dtype_bytes_per_group(MgtmDtype dtype) {
    switch (dtype) {
        case MgtmDtype::Q8_0:    return 34ull;
        case MgtmDtype::Q2_DP4A: return 18ull;
        case MgtmDtype::Q3_DP4A: return 50ull;
        case MgtmDtype::Q4_DP4A: return 66ull;
        default:                 return 0ull;
    }
}

MGTM_HD inline constexpr uint32_t unpack_q2_dp4a(uint32_t word, uint32_t sub_idx) {
    return (word >> (sub_idx * 2u)) & 0x03030303u;
}

MGTM_HD inline constexpr uint32_t unpack_q3_dp4a(uint32_t ql_word, uint16_t qh_word, uint32_t sub_idx) {
    const uint32_t lo = (ql_word >> (sub_idx * 2u)) & 0x03030303u;
    const uint32_t nib = ((uint32_t)qh_word >> (sub_idx * 4u)) & 0xFu;
    const uint32_t hi = (nib * 0x00810204u) & 0x04040404u;
    return lo | hi;
}

MGTM_HD inline constexpr uint32_t unpack_q4_dp4a(uint32_t word, uint32_t sub_idx) {
    return (word >> (sub_idx * 4u)) & 0x0F0F0F0Fu;
}

}  // namespace mgtm
