#include "monteforge/numerics.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace extensions {
struct ExtClass24 {
  f64 meth_24_1(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_2(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_3(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_4(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_5(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_6(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_7(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_8(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_9(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_10(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_11(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_12(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_13(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_14(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_15(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_16(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_17(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_18(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_19(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_20(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_21(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_22(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_23(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_24(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_25(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_26(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_27(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_28(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_29(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_30(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_31(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_32(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_33(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_34(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_35(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_36(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_37(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_38(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_39(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_40(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_41(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_42(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_43(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_24_44(f64 x, const std::vector<f64>& v) {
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
f64 run_ext_24(rng::Rng& r, int n) {
  std::vector<f64> buf(30,0.1);
  f64 tot=0;
  for(int k=0;k<n;++k) tot += ExtClass24().meth_24_1(r.next_f64(),buf);
  return tot/n;
}
}}
