#pragma once
// The architectures a Hugging Face folder can be opened as (hf_folder.hpp). A new architecture: one row in hf_arch.cpp
// plus its map function in arch_<name>.cpp, written with HfFolder's builders.
#include "hf_folder.hpp"

namespace tqllm {

struct HfArch {
    const char * hf;    // config.json architectures[0]
    const char * arch;  // the engine's general.architecture
    void (*map)(const HfFolder & h, GgufFile & f);
};

const HfArch * hf_arch(const std::string & hf_name);

// arch_minimax_m3.cpp, arch_minimax_m3_dspark.cpp
void hf_map_minimax_m3(const HfFolder & h, GgufFile & f);
void hf_map_minimax_m3_dspark(const HfFolder & h, GgufFile & f);
void hf_map_qwen4_exp(const HfFolder & h, GgufFile & f);  // arch_qwen4_exp.cpp
std::vector<bool> qwen4_exp_metadata(const HfFolder & h, GgufFile & f, const std::vector<double> & ple_layers);
void fitq_map_qwen4_exp(const fitq::File & source, const HfFolder & h, GgufFile & f);

// Host payload of a FITQ matrix (also the header of each padded expert slot).
// Parts follow in order: input sign bits, FP16 row scales, output sign bits,
// streams. All fields are little-endian; reserved bytes and slot padding are zero.
struct FitqMat {
    uint32_t magic = 0x51544946;  // "FITQ"
    uint8_t code = 0, rot_in_log2 = 0, rot_out_log2 = 0, flags = 0;
    uint32_t rows = 0, cols = 0;  // rows includes the LM head (> 65535)
    uint32_t sign_bytes = 0, row_scale_bytes = 0, out_sign_bytes = 0, stream_bytes = 0, slot_bytes = 0;
    float unit = 1, centre = 128;
    uint32_t reserved[5]{};
};
static_assert(sizeof(FitqMat) == 64);

void hf_map_qwen35(const HfFolder & h, GgufFile & f);     // arch_qwen35.cpp
void hf_map_inkling2_loop(const HfFolder & h, GgufFile & f);  // arch_inkling2_loop.cpp

}  // namespace tqllm
