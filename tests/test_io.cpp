#include "monteforge/types.hpp"
#include "test_framework.hpp"
#include "monteforge/io.hpp"
#include <vector>
namespace { void run_io() {
  using namespace monteforge; std::vector<f64> v={1.1,2.2,3.3};
  bool ok = io::write_checkpoint("tmp_mf_ck.bin", v, 1);
  MONTE_REQUIRE(ok);
  auto v2 = io::read_checkpoint<f64>("tmp_mf_ck.bin");
  MONTE_REQUIRE(v2.size()==3);
  note_case();
} int _ = (monteforge::test::register_test("io_checkpoint", run_io), 0); }
