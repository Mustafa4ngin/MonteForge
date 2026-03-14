#include "monteforge/numerics.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace extensions {
struct ExtClass3 {
  f64 meth_3_1(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_2(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_3(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_4(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_5(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_6(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_7(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_8(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_9(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_10(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_11(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_12(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_13(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_14(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_15(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_16(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_17(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_18(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_19(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_20(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_21(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_22(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_23(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_24(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_25(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_26(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_27(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_28(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_29(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_30(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_31(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_32(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_33(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_34(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_35(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_36(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_37(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_38(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_39(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_40(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_41(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_42(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_43(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_3_44(f64 x, const std::vector<f64>& v) {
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
f64 run_ext_3(rng::Rng& r, int n) {
  std::vector<f64> buf(30,0.1);
  f64 tot=0;
  for(int k=0;k<n;++k) tot += ExtClass3().meth_3_1(r.next_f64(),buf);
  return tot/n;
}
}}
