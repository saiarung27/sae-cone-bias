/* Two groups or one? Log-likelihood per token of two groups (plus a wider middle group for tokens with both)
   minus one group. r = q / p is the token's position across the ray, base its noise variance. In both models a group may
   also spread with strength (sd s, tried on a grid), so extra spread alone is not evidence for two groups. */
#include <math.h>
#include <stdlib.h>
#define G 13
double evidence(const float *r, const float *base, int n, double sd, const double *tail_lo, const double *tail_hi, int tails, int iters) {
    double one = -1e300, best = -1e300; const float c = 0.9189385332f;
    for (int g = 0; g < G; g++) {
        const float s2 = (float)(0.1 * g * sd * 0.1 * g * sd); double a = 0, b = 0, l = 0;
        for (int i = 0; i < n; i++) { float iv = 1.f / (base[i] + s2); a += r[i] * iv; b += iv; }
        const float t = (float)(a / b);
        for (int i = 0; i < n; i++) { float v = base[i] + s2, d = r[i] - t; l += -.5f * d * d / v - .5f * logf(v) - c; }
        if (l > one) one = l;
        for (int k = 0; k < tails; k++) {
            double t0 = tail_lo[k], t1 = tail_hi[k], t2 = .5 * (t0 + t1), w0 = 1. / 3, w1 = 1. / 3, w2 = 1. / 3, L = 0;
            for (int it = 0; it < iters; it++) {
                const float x0 = t0, x1 = t1, x2 = t2, u0 = fmax(w0, 1e-6), u1 = fmax(w1, 1e-6), u2 = fmax(w2, 1e-6), wide = (float)(.0225 * (t1 - t0) * (t1 - t0));
                double n0 = 0, n1 = 0, n2 = 0, a0 = 0, a1 = 0, a2 = 0, b0 = 0, b1 = 0, b2 = 0; L = 0;
                for (int i = 0; i < n; i++) {
                    const float v = base[i] + s2, iv = 1.f / v, iw = 1.f / (v + wide), d0 = r[i] - x0, d1 = r[i] - x1, d2 = r[i] - x2;
                    const float e0 = -.5f * d0 * d0 * iv, e1 = -.5f * d1 * d1 * iv, e2 = -.5f * d2 * d2 * iw;
                    float m = e0 > e1 ? e0 : e1; m = m > e2 ? m : e2;
                    const float f0 = u0 * expf(e0 - m), f1 = u1 * expf(e1 - m), f2 = u2 * expf(e2 - m) * sqrtf(v * iw), s = f0 + f1 + f2, is = 1.f / s;
                    const float p0 = f0 * is, p1 = f1 * is, p2 = f2 * is; n0 += p0; n1 += p1; n2 += p2;
                    b0 += p0 * iv; b1 += p1 * iv; b2 += p2 * iw; a0 += p0 * iv * r[i]; a1 += p1 * iv * r[i]; a2 += p2 * iw * r[i];
                    L += m + logf(s) - .5f * logf(v) - c;
                }
                w0 = n0 / n; w1 = n1 / n; w2 = n2 / n; t0 = a0 / fmax(b0, 1e-9); t1 = a1 / fmax(b1, 1e-9); t2 = a2 / fmax(b2, 1e-9);
                t2 = fmin(fmax(t2, fmin(t0, t1)), fmax(t0, t1));
            }
            if (L > best) best = L;
        }
    }
    return (best - one) / n;
}
