#include "monteforge/numerics.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
#include <cmath>
#include <algorithm>

namespace monteforge {
namespace numerics {

f64 brent(const std::function<f64(f64)>& f, f64 a, f64 b, f64 tol, int maxit) {
    f64 fa = f(a), fb = f(b);
    if (fa * fb >= 0) return (a+b)/2;
    if (std::abs(fa) < std::abs(fb)) { std::swap(a,b); std::swap(fa,fb); }
    f64 c = a, fc = fa;
    bool mflag = true;
    f64 d = 0;
    for (int it=0; it<maxit; ++it) {
        if (std::abs(fa - fb) < tol) break;
        f64 s;
        if (fa != fc && fb != fc) {
            s = a*fb*fc / ((fa-fb)*(fa-fc)) + b*fa*fc / ((fb-fa)*(fb-fc)) + c*fa*fb / ((fc-fa)*(fc-fb));
        } else {
            s = b - fb * (b-a) / (fb - fa);
        }
        if ( (s < (3*a + b)/4 || s > b) ||
             (mflag && std::abs(s-b) >= std::abs(b-c)/2) ||
             (!mflag && std::abs(s-b) >= std::abs(c-d)/2) ||
             (mflag && std::abs(b-c) < tol) ||
             (!mflag && std::abs(c-d) < tol) ) {
            s = (a + b) / 2;
            mflag = true;
        } else mflag = false;
        f64 fs = f(s);
        d = c; c = b;
        if (fa * fs < 0) { b = s; fb = fs; }
        else { a = s; fa = fs; }
        if (std::abs(fa) < std::abs(fb)) { std::swap(a,b); std::swap(fa,fb); }
        if (std::abs(b-a) < tol) break;
    }
    return (a+b)/2;
}

f64 newton(const std::function<f64(f64)>& f, const std::function<f64(f64)>& df, f64 x0, f64 tol, int maxit) {
    f64 x = x0;
    for (int i=0; i<maxit; ++i) {
        f64 fx = f(x);
        if (std::abs(fx) < tol) return x;
        f64 dfx = df(x);
        if (std::abs(dfx) < 1e-300) break;
        x = x - fx / dfx;
    }
    return x;
}

OptRes nelder_mead(const std::function<f64(const std::vector<f64>&)>& f, std::vector<f64> x0, f64 tol, int maxit) {
    int n = x0.size();
    std::vector<std::vector<f64>> simplex(n+1, x0);
    for (int i=0; i<n; ++i) {
        simplex[i+1][i] += 0.1;
    }
    std::vector<f64> vals(n+1);
    for (int i=0; i<=n; ++i) vals[i] = f(simplex[i]);
    for (int it=0; it<maxit; ++it) {
        std::vector<int> idx(n+1); for (int i=0;i<=n;++i) idx[i]=i;
        std::sort(idx.begin(), idx.end(), [&](int a,int b){return vals[a]<vals[b];});
        f64 f1 = vals[idx[0]], fn = vals[idx[n-1]], fn1 = vals[idx[n]];
        if (fn1 - f1 < tol) {
            OptRes r {simplex[idx[0]], f1, it, true};
            return r;
        }
        // centroid
        std::vector<f64> c(n,0);
        for (int i=0; i<n; ++i) for (int j=0; j<n; ++j) c[j] += simplex[idx[i]][j];
        for (auto& v : c) v /= n;
        // reflect
        std::vector<f64> xr(n);
        for (int j=0; j<n; ++j) xr[j] = c[j] + 1.0*(c[j] - simplex[idx[n]][j]);
        f64 fr = f(xr);
        if (fr < f1) {
            // expand
            std::vector<f64> xe(n);
            for (int j=0; j<n; ++j) xe[j] = c[j] + 2.0*(c[j] - simplex[idx[n]][j]);
            f64 fe = f(xe);
            if (fe < fr) { simplex[idx[n]] = xe; vals[idx[n]] = fe; }
            else { simplex[idx[n]] = xr; vals[idx[n]] = fr; }
        } else if (fr < fn) {
            simplex[idx[n]] = xr; vals[idx[n]] = fr;
        } else {
            // contract
            std::vector<f64> xc(n);
            for (int j=0; j<n; ++j) xc[j] = c[j] + 0.5*(simplex[idx[n]][j] - c[j]);
            f64 fc = f(xc);
            if (fc < fn1) { simplex[idx[n]] = xc; vals[idx[n]] = fc; }
            else {
                for (int i=1; i<=n; ++i) {
                    for (int j=0; j<n; ++j) simplex[idx[i]][j] = simplex[idx[0]][j] + 0.5*(simplex[idx[i]][j] - simplex[idx[0]][j]);
                    vals[idx[i]] = f(simplex[idx[i]]);
                }
            }
        }
    }
    int best = 0; for (int i=1;i<=n;++i) if (vals[i] < vals[best]) best=i;
    return {simplex[best], vals[best], maxit, false};
}

std::vector<f64> rk4(const std::function<f64(f64,f64)>& f, f64 y0, f64 t0, f64 t1, int nsteps) {
    std::vector<f64> y(nsteps+1);
    y[0] = y0;
    f64 h = (t1-t0)/nsteps;
    f64 t = t0;
    for (int i=0; i<nsteps; ++i) {
        f64 k1 = f(t, y[i]);
        f64 k2 = f(t + h/2, y[i] + h*k1/2);
        f64 k3 = f(t + h/2, y[i] + h*k2/2);
        f64 k4 = f(t + h, y[i] + h*k3);
        y[i+1] = y[i] + h*(k1 + 2*k2 + 2*k3 + k4)/6;
        t += h;
    }
    return y;
}

std::vector<f64> euler(const std::function<f64(f64,f64)>& f, f64 y0, f64 t0, f64 t1, int nsteps) {
    std::vector<f64> y(nsteps+1);
    y[0] = y0;
    f64 h = (t1-t0)/nsteps;
    f64 t = t0;
    for (int i=0; i<nsteps; ++i) {
        y[i+1] = y[i] + h * f(t, y[i]);
        t += h;
    }
    return y;
}

bool solve_tridiag(const std::vector<f64>& a, const std::vector<f64>& b, const std::vector<f64>& c, const std::vector<f64>& d, std::vector<f64>& x) {
    int n = b.size();
    if (n==0) return false;
    std::vector<f64> cp(n), dp(n);
    cp[0] = c[0] / b[0];
    dp[0] = d[0] / b[0];
    for (int i=1; i<n; ++i) {
        f64 den = b[i] - a[i] * cp[i-1];
        cp[i] = c[i] / den;
        dp[i] = (d[i] - a[i] * dp[i-1]) / den;
    }
    x.resize(n);
    x[n-1] = dp[n-1];
    for (int i=n-2; i>=0; --i) {
        x[i] = dp[i] - cp[i] * x[i+1];
    }
    return true;
}

f64 det_2x2(f64 a11, f64 a12, f64 a21, f64 a22) {
    return a11*a22 - a12*a21;
}

void fft(std::vector<std::complex<f64>>& x) {
    int n = x.size();
    if (n <= 1) return;
    std::vector<std::complex<f64>> even(n/2), odd(n/2);
    for (int i=0; i<n/2; ++i) { even[i] = x[2*i]; odd[i] = x[2*i+1]; }
    fft(even); fft(odd);
    for (int i=0; i<n/2; ++i) {
        std::complex<f64> t = std::polar(1.0, -2 * PI * i / n) * odd[i];
        x[i] = even[i] + t;
        x[i + n/2] = even[i] - t;
    }
}

void ifft(std::vector<std::complex<f64>>& x) {
    int n = x.size();
    for (auto& v : x) v = std::conj(v);
    fft(x);
    for (auto& v : x) v = std::conj(v) / (f64)n;
}

} // namespace numerics
} // namespace monteforge
