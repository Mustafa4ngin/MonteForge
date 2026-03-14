#include "monteforge/numerics.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace extensions {
struct ExtClass14 {
  f64 meth_14_1(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_2(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_3(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_4(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_5(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_6(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_7(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_8(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_9(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_10(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_11(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_12(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_13(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_14(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_15(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_16(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_17(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_18(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_19(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_20(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_21(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_22(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_23(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_24(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_25(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_26(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_27(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_28(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_29(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_30(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_31(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_32(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_33(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_34(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_35(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_36(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_37(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_38(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_39(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_40(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_41(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_42(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_43(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_14_44(f64 x, const std::vector<f64>& v) {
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
f64 run_ext_14(rng::Rng& r, int n) {
  std::vector<f64> buf(30,0.1);
  f64 tot=0;
  for(int k=0;k<n;++k) tot += ExtClass14().meth_14_1(r.next_f64(),buf);
  return tot/n;
}
}}
