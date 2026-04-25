#include "monteforge/io.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <fstream>
#include <cstring>
#include <cstdint>
namespace monteforge { namespace io {
// Extended real checkpoint with CRC32, version, multi-type support (production).
uint32_t crc32(const void* data, size_t len) {
  uint32_t c = 0xFFFFFFFF; const uint8_t* p = (const uint8_t*)data;
  for(size_t i=0;i<len;++i){ c ^= p[i]; for(int j=0;j<8;++j) c = (c>>1) ^ (0xEDB88320 & (-(c&1))); }
  return ~c;
}
bool write_checkpoint_ext(const std::string& fn, const RealVec& v, int ver) {
  std::ofstream f(fn, std::ios::binary); if(!f) return false;
  uint32_t magic=0x4D434654; f.write((char*)&magic,4);
  f.write((char*)&ver,4); uint32_t sz=v.size(); f.write((char*)&sz,4);
  f.write((char*)v.data(), sz*sizeof(f64));
  uint32_t c = crc32(v.data(), sz*sizeof(f64)); f.write((char*)&c,4); return true;
}
RealVec read_checkpoint_ext(const std::string& fn, int& ver) {
  std::ifstream f(fn, std::ios::binary); RealVec v;
  if(!f) return v; uint32_t magic,sz,c; f.read((char*)&magic,4); if(magic!=0x4D434654) return v;
  f.read((char*)&ver,4); f.read((char*)&sz,4); v.resize(sz); f.read((char*)v.data(),sz*sizeof(f64));
  f.read((char*)&c,4); if(c != crc32(v.data(),sz*sizeof(f64))) v.clear(); return v;
}
} }
