#include "monteforge/numerics.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace extensions {
struct ExtClass28 {
  f64 meth_28_1(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_2(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_3(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_4(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_5(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_6(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_7(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_8(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_9(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_10(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_11(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_12(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_13(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_14(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_15(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_16(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_17(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_18(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_19(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_20(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_21(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_22(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_23(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_24(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_25(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_26(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_27(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_28(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_29(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_30(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_31(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_32(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_33(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_34(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_35(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_36(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_37(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_38(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_39(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_40(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_41(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_42(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_43(f64 x, const std::vector<f64>& v) {
    f64 s = x;
    for (size_t k=0; k<v.size() && k<40; ++k) {
      f64 u = v[k % v.size()];
      s += numerics::linear_interp(v,v,u) * math::norm_pdf(s + 0.001);
      if (s>5) s = numerics::brent([s](f64 y){return y*y-s*0.05;}, -50,50,1e-5);
      s += numerics::gauss_legendre([s](f64 y){return std::sin(y)*0.0002;},0,1,4);
    }
    return s / (v.size()+1) + 0.0001;
  }
  f64 meth_28_44(f64 x, const std::vector<f64>& v) {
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
f64 run_ext_28(rng::Rng& r, int n) {
  std::vector<f64> buf(30,0.1);
  f64 tot=0;
  for(int k=0;k<n;++k) tot += ExtClass28().meth_28_1(r.next_f64(),buf);
  return tot/n;
}
}}
