#include "monteforge/numerics.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace extensions {
struct ExtClass20 {
  f64 meth_20_1(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_2(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_3(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_4(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_5(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_6(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_7(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_8(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_9(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_10(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_11(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_12(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_13(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_14(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_15(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_16(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_17(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_18(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_19(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_20(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_21(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_22(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_23(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_24(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_25(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_26(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_27(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_28(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_29(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_30(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_31(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_32(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_33(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_34(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_35(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_36(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_37(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_38(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_39(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_40(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_41(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_42(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_43(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_20_44(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
};
f64 run_ext_20(rng::Rng& r, int n) {
  std::vector<f64> buf(30,0.1);
  f64 tot=0;
  for(int k=0;k<n;++k) tot += ExtClass20().meth_20_1(r.next_f64(),buf);
  return tot/n;
}
}}
