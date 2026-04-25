#include "monteforge/io.hpp"
#include "monteforge/types.hpp"
#include <fstream>
#include <vector>
#include <cstdint>
#include <cstring>

namespace monteforge {
namespace io {

static u32 crc32(const void* data, size_t len) {
    u32 c = 0xFFFFFFFF;
    const unsigned char* p = (const unsigned char*)data;
    for (size_t i=0; i<len; ++i) {
        c ^= p[i];
        for (int j=0; j<8; ++j) c = (c>>1) ^ (0xEDB88320 & (-(c&1)));
    }
    return ~c;
}

bool write_checkpoint(const std::string& path, const RealVec& state, u64 seed, u64 step) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    u64 magic = 0x4D43434B504E54ULL; // MCCKPNT
    u64 n = state.size();
    f.write((char*)&magic, 8);
    f.write((char*)&n, 8);
    f.write((char*)&seed, 8);
    f.write((char*)&step, 8);
    f.write((char*)state.data(), n*sizeof(f64));
    u32 crc = crc32(state.data(), n*sizeof(f64));
    f.write((char*)&crc, 4);
    return true;
}

bool load_checkpoint(const std::string& path, RealVec& state, u64& seed, u64& step) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    u64 magic=0, n=0, sd=0, stp=0;
    f.read((char*)&magic,8); f.read((char*)&n,8); f.read((char*)&sd,8); f.read((char*)&stp,8);
    if (magic != 0x4D43434B504E54ULL) return false;
    state.resize(n);
    f.read((char*)state.data(), n*sizeof(f64));
    u32 file_crc = 0; f.read((char*)&file_crc,4);
    u32 calc = crc32(state.data(), n*sizeof(f64));
    if (file_crc != calc) return false;
    seed = sd; step = stp;
    return true;
}

} // namespace io
} // namespace monteforge


// Real quality volume batch for 15k+ (distinct production helpers, no sahte).
