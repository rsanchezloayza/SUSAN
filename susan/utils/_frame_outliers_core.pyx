# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False, language_level=3
"""Core of :func:`susan.utils.remove_frame_outliers`: one workspace per frame size, reused across frames.

Gaussian blurs are separable: a direct kernel (truncated at 4 sigma) up to ``direct_max`` and three box passes
(running sums in double) above it, so a blur costs the same at any sigma. Borders reflect (d c b a | a b c d)."""

import numpy as np
from libc.math cimport sqrt, exp, log, cos, floor, ceil, fabs, isfinite, M_PI
from libc.stdint cimport uint64_t
from libc.string cimport memcpy, memset

ctypedef unsigned char u8

cdef enum:
    KER_MAX = 128


cdef inline Py_ssize_t _refl(Py_ssize_t i, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t p = 2 * n
    i = i % p
    if i < 0:
        i += p
    if i >= n:
        i = p - 1 - i
    return i


cdef float _select(float* a, Py_ssize_t n, Py_ssize_t k) noexcept nogil:
    """k-th smallest of a[0..n) (reorders a)."""
    cdef Py_ssize_t l = 0, r = n - 1, i, j
    cdef float piv, t, x0, x1, x2
    while r > l:
        x0 = a[l]
        x1 = a[(l + r) // 2]
        x2 = a[r]
        if x0 > x1:
            t = x0; x0 = x1; x1 = t
        if x1 > x2:
            x1 = x2
        if x0 > x1:
            x1 = x0
        piv = x1
        i = l
        j = r
        while i <= j:
            while a[i] < piv:
                i += 1
            while a[j] > piv:
                j -= 1
            if i <= j:
                t = a[i]; a[i] = a[j]; a[j] = t
                i += 1
                j -= 1
        if k <= j:
            r = j
        elif k >= i:
            l = i
        else:
            break
    return a[k]


cdef inline uint64_t _sm64(uint64_t* s) noexcept nogil:
    s[0] += <uint64_t>0x9E3779B97F4A7C15
    cdef uint64_t z = s[0]
    z = (z ^ (z >> 30)) * <uint64_t>0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * <uint64_t>0x94D049BB133111EB
    return z ^ (z >> 31)


cdef inline double _unif(uint64_t* s) noexcept nogil:
    return ((_sm64(s) >> 11) + 1) * (1.0 / 9007199254740992.0)


cdef class FrameOutliersCore:
    """Workspace for (H, W) frames. Stages: detect, gain, background, compose, remove_background."""
    cdef Py_ssize_t H, W, N, n_samp
    cdef float[::1] xw, P0, P1, P2, t1, t2, Z0, Z1, bg, sd, G, samp, reg
    cdef u8[::1] valid, keep, M, m1, m2, done
    cdef int[::1] lab, queue
    cdef double[::1] la, lb, acc
    cdef double ker[2 * KER_MAX + 1]
    cdef double direct_max, fill_tol
    cdef int fill_min_run
    cdef public bint has_fill
    cdef public float fill
    cdef public int n_regions

    def __init__(self, int H, int W, double direct_max, int n_samples, double fill_tol, int fill_min_run):
        self.H = H
        self.W = W
        self.N = <Py_ssize_t>H * W
        self.direct_max = direct_max
        self.fill_tol = fill_tol
        self.fill_min_run = fill_min_run
        self.n_samp = min(<Py_ssize_t>n_samples, self.N)
        f = lambda: np.zeros(self.N, np.float32)
        self.xw, self.P0, self.P1, self.P2, self.t1, self.t2 = f(), f(), f(), f(), f(), f()
        self.Z0, self.Z1, self.bg, self.sd, self.G = f(), f(), f(), f(), f()
        self.samp = np.zeros(self.n_samp, np.float32)
        self.reg = np.zeros(self.N // 3 + 2, np.float32)
        b = lambda: np.zeros(self.N, np.uint8)
        self.valid, self.keep, self.M, self.m1, self.m2, self.done = b(), b(), b(), b(), b(), b()
        self.lab = np.zeros(self.N, np.int32)
        self.queue = np.zeros(self.N, np.int32)
        L = max(H, W) + 2 * KER_MAX + 2
        self.la = np.zeros(L, np.float64)
        self.lb = np.zeros(L, np.float64)
        self.acc = np.zeros(L, np.float64)
        self.has_fill = False
        self.fill = 0
        self.n_regions = 0

    # ------------------------------------------------------------------ blurs
    cdef void _box_line(self, const double* src, double* dst, Py_ssize_t n, int r) noexcept nogil:
        cdef double s = 0, inv = 1.0 / (2 * r + 1)
        cdef Py_ssize_t j
        for j in range(-r, r + 1):
            s += src[_refl(j, n)]
        for j in range(n):
            dst[j] = s * inv
            s += src[_refl(j + r + 1, n)] - src[_refl(j - r, n)]

    cdef void _box_cols(self, const float* src, float* dst, int r) noexcept nogil:
        cdef Py_ssize_t H = self.H, W = self.W, i, j, k
        cdef double* acc = &self.acc[0]
        cdef double inv = 1.0 / (2 * r + 1)
        cdef const float* a
        cdef const float* b
        cdef float* o
        memset(acc, 0, W * sizeof(double))
        for k in range(-r, r + 1):
            a = src + _refl(k, H) * W
            for j in range(W):
                acc[j] += a[j]
        for i in range(H):
            o = dst + i * W
            for j in range(W):
                o[j] = <float>(acc[j] * inv)
            a = src + _refl(i + r + 1, H) * W
            b = src + _refl(i - r, H) * W
            for j in range(W):
                acc[j] += a[j] - b[j]

    cdef void _gauss(self, const float* src, float* dst, double sigma) noexcept nogil:
        """dst = gaussian(src, sigma); dst must not be t1 / t2, src may be dst."""
        cdef Py_ssize_t H = self.H, W = self.W, i, j, k
        cdef int r, wl, wu, m, p
        cdef int w[3]
        cdef double s, wi
        cdef double* la = &self.la[0]
        cdef double* lb = &self.lb[0]
        cdef double* acc = &self.acc[0]
        cdef float* t1 = &self.t1[0]
        cdef float* t2 = &self.t2[0]
        cdef const float* row
        if sigma <= 0:
            if src != dst:
                memcpy(dst, src, self.N * sizeof(float))
            return
        if sigma <= self.direct_max:
            r = <int>(4.0 * sigma + 0.5)
            if r > KER_MAX:
                r = KER_MAX
            s = 0
            for k in range(2 * r + 1):
                self.ker[k] = exp(-0.5 * (k - r) * (k - r) / (sigma * sigma))
                s += self.ker[k]
            for k in range(2 * r + 1):
                self.ker[k] /= s
            for i in range(H):
                row = src + i * W
                for j in range(W + 2 * r):
                    la[j] = row[_refl(j - r, W)]
                for j in range(W):
                    s = 0
                    for k in range(2 * r + 1):
                        s += self.ker[k] * la[j + k]
                    t1[i * W + j] = <float>s
            for i in range(H):
                memset(acc, 0, W * sizeof(double))
                for k in range(2 * r + 1):
                    row = t1 + _refl(i + k - r, H) * W
                    for j in range(W):
                        acc[j] += self.ker[k] * row[j]
                for j in range(W):
                    dst[i * W + j] = <float>acc[j]
            return
        wi = sqrt(4.0 * sigma * sigma + 1.0)
        wl = <int>floor(wi)
        if wl % 2 == 0:
            wl -= 1
        if wl < 1:
            wl = 1
        wu = wl + 2
        m = <int>floor((12.0 * sigma * sigma - 3.0 * wl * wl - 12.0 * wl - 9.0) / (-4.0 * wl - 4.0) + 0.5)
        for p in range(3):
            w[p] = (wl - 1) // 2 if p < m else (wu - 1) // 2
        for i in range(H):
            row = src + i * W
            for j in range(W):
                la[j] = row[j]
            self._box_line(la, lb, W, w[0])
            self._box_line(lb, la, W, w[1])
            self._box_line(la, lb, W, w[2])
            for j in range(W):
                t1[i * W + j] = <float>lb[j]
        self._box_cols(t1, t2, w[0])
        self._box_cols(t2, t1, w[1])
        self._box_cols(t1, dst, w[2])

    cdef int _cascade(self, const float* val, const u8* kp, float* out, const u8* need, double sigma0, double wmin,
                      double sig_max, bint kept_first) noexcept nogil:
        """out[p] (need[p]) = masked gaussian of val over kp at the smallest sigma0 * 2^k whose kept weight >= wmin
        (kept pixels take the first level when kept_first). Uses P0, P1, P2, done. Returns the unresolved count."""
        cdef Py_ssize_t N = self.N, p
        cdef float* P0 = &self.P0[0]
        cdef float* P1 = &self.P1[0]
        cdef float* P2 = &self.P2[0]
        cdef u8* done = &self.done[0]
        cdef double sigma = sigma0
        cdef Py_ssize_t left = 0
        cdef int level = 0
        for p in range(N):
            done[p] = 0 if need[p] else 1
            if need[p]:
                left += 1
        while left > 0 and sigma <= sig_max:
            for p in range(N):
                P0[p] = val[p] if kp[p] else 0
            self._gauss(P0, P1, sigma)
            for p in range(N):
                P0[p] = 1 if kp[p] else 0
            self._gauss(P0, P2, sigma)
            for p in range(N):
                if not done[p] and (P2[p] >= wmin or (kept_first and level == 0 and kp[p] and P2[p] > 0)):
                    out[p] = P1[p] / P2[p]
                    done[p] = 1
                    left -= 1
            sigma *= 2
            level += 1
        return <int>left

    cdef float _median_kept(self, const float* v, const u8* kp) noexcept nogil:
        cdef Py_ssize_t N = self.N, p, n = 0, nk = 0, stride
        cdef float* s = &self.samp[0]
        for p in range(N):
            if kp[p]:
                nk += 1
        if nk == 0:
            return 0
        stride = max(<Py_ssize_t>1, nk // self.n_samp + 1)
        nk = 0
        for p in range(N):
            if kp[p]:
                if nk % stride == 0 and n < self.n_samp:
                    s[n] = v[p]
                    n += 1
                nk += 1
        return _select(s, n, n // 2)

    # --------------------------------------------------------------- detection
    cdef void _band(self, const float* inner, const float* outer, bint bright, Py_ssize_t stride) noexcept nogil:
        cdef Py_ssize_t N = self.N, p, n = 0, nk = 0
        cdef float* s = &self.samp[0]
        cdef float* Z0 = &self.Z0[0]
        cdef float* Z1 = &self.Z1[0]
        cdef const u8* kp = &self.keep[0]
        cdef const u8* vd = &self.valid[0]
        cdef float med, sdv, z
        cdef double inv
        for p in range(N):
            if kp[p]:
                if nk % stride == 0 and n < self.n_samp:
                    s[n] = inner[p] - outer[p]
                    n += 1
                nk += 1
        if n < 16:
            return
        med = _select(s, n, n // 2)
        for p in range(n):
            s[p] = fabs(s[p] - med)
        sdv = 1.4826 * _select(s, n, n // 2)
        if not sdv > 0:
            return
        inv = 1.0 / sdv
        for p in range(N):
            if vd[p]:
                z = <float>((inner[p] - outer[p] - med) * inv)
                if z < Z0[p]:
                    Z0[p] = z
                if bright and z > Z1[p]:
                    Z1[p] = z

    cdef void _grow(self, const float* Z, float sgn, double T, double Tlo, u8* out, int dil) noexcept nogil:
        """Regions of sgn*Z > Tlo holding a pixel > T (4-connected, valid pixels), dilated by dil px (cross and
        square steps alternating: an octagon, close to a disk)."""
        cdef Py_ssize_t H = self.H, W = self.W, N = self.N, p, q, head = 0, tail = 0, i, j
        cdef int* Q = &self.queue[0]
        cdef const u8* vd = &self.valid[0]
        cdef u8* tmp = &self.m2[0]
        cdef int it
        memset(out, 0, N)
        for p in range(N):
            if vd[p] and sgn * Z[p] > T:
                out[p] = 1
                Q[tail] = <int>p
                tail += 1
        while head < tail:
            p = Q[head]
            head += 1
            i = p // W
            j = p - i * W
            if i > 0:
                q = p - W
                if vd[q] and not out[q] and sgn * Z[q] > Tlo:
                    out[q] = 1; Q[tail] = <int>q; tail += 1
            if i < H - 1:
                q = p + W
                if vd[q] and not out[q] and sgn * Z[q] > Tlo:
                    out[q] = 1; Q[tail] = <int>q; tail += 1
            if j > 0:
                q = p - 1
                if vd[q] and not out[q] and sgn * Z[q] > Tlo:
                    out[q] = 1; Q[tail] = <int>q; tail += 1
            if j < W - 1:
                q = p + 1
                if vd[q] and not out[q] and sgn * Z[q] > Tlo:
                    out[q] = 1; Q[tail] = <int>q; tail += 1
        for it in range(dil):
            memcpy(tmp, out, N)
            for p in range(N):
                if tmp[p] or not vd[p]:
                    continue
                i = p // W
                j = p - i * W
                if (i > 0 and tmp[p - W]) or (i < H - 1 and tmp[p + W]) or (j > 0 and tmp[p - 1]) or (j < W - 1 and tmp[p + 1]):
                    out[p] = 1
                elif it % 2 == 1 and ((i > 0 and ((j > 0 and tmp[p - W - 1]) or (j < W - 1 and tmp[p - W + 1]))) or
                                      (i < H - 1 and ((j > 0 and tmp[p + W - 1]) or (j < W - 1 and tmp[p + W + 1])))):
                    out[p] = 1

    def detect(self, float[:, ::1] x, double[::1] scales, double[::1] blurs, int n_bright, double T, double Tlo,
               int passes, int dil, double sigma0, double wmin):
        """Fill border, valid pixels, working frame and the outlier mask M (two-sided multi-scale DoG, per-scale
        robust z, hysteresis). Leaves the region strength max(-zmin, zmax_bright) in Z0."""
        if x.shape[0] != self.H or x.shape[1] != self.W:
            raise ValueError('frame (%d, %d), workspace (%d, %d)' % (x.shape[0], x.shape[1], self.H, self.W))
        cdef Py_ssize_t H = self.H, W = self.W, N = self.N, p, nk, stride, n, L
        cdef int ns = scales.shape[0], nb = blurs.shape[0], jb, k, ps
        cdef const float* xp = &x[0, 0]
        cdef float* xw = &self.xw[0]
        cdef u8* vd = &self.valid[0]
        cdef u8* kp = &self.keep[0]
        cdef u8* Mp = &self.M[0]
        cdef u8* m1 = &self.m1[0]
        cdef float* Z0 = &self.Z0[0]
        cdef float* Z1 = &self.Z1[0]
        cdef float* ring[3]
        cdef int run = 0, best = 0, x0, y0
        cdef float cur = 0, bestv = 0, v, med
        cdef bint any_bad = False
        ring[0] = &self.P0[0]
        ring[1] = &self.P1[0]
        ring[2] = &self.P2[0]
        if nb != ns + 1:
            raise ValueError('blurs must have len(scales) + 1 entries')
        with nogil:
            L = 2 * (W + H) - 4
            for n in range(L):
                if n < W:
                    x0 = <int>n; y0 = 0
                elif n < W + H - 1:
                    x0 = <int>(W - 1); y0 = <int>(n - W + 1)
                elif n < 2 * W + H - 2:
                    x0 = <int>(W - 1 - (n - W - H + 2)); y0 = <int>(H - 1)
                else:
                    x0 = 0; y0 = <int>(H - 1 - (n - 2 * W - H + 3))
                v = xp[x0 + <Py_ssize_t>y0 * W]
                if n > 0 and fabs(v - cur) <= self.fill_tol * max(fabs(cur), 1.0):
                    run += 1
                else:
                    cur = v
                    run = 1
                if run > best:
                    best = run
                    bestv = cur
            self.has_fill = best >= self.fill_min_run
            self.fill = bestv
            for p in range(N):
                v = xp[p]
                vd[p] = 1
                if not isfinite(v) or (self.has_fill and fabs(v - bestv) <= self.fill_tol * max(fabs(bestv), 1.0)):
                    vd[p] = 0
                    any_bad = True
                xw[p] = v if vd[p] else 0
            if any_bad:
                for p in range(N):
                    m1[p] = 1 - vd[p]
                if self._cascade(xp, vd, xw, m1, sigma0, wmin, 4.0 * max(H, W), False) > 0:
                    med = self._median_kept(xp, vd)
                    for p in range(N):
                        if not vd[p] and not self.done[p]:
                            xw[p] = med
            memset(Mp, 0, N)
            for ps in range(passes):
                nk = 0
                for p in range(N):
                    kp[p] = vd[p] and not Mp[p]
                    if kp[p]:
                        nk += 1
                    Z0[p] = 0
                    Z1[p] = 0
                stride = max(<Py_ssize_t>1, nk // self.n_samp + 1)
                for jb in range(nb):
                    self._gauss(xw, ring[jb % 3], blurs[jb])
                    if jb == 0:
                        self._band(xw, ring[0], 0 < n_bright, stride)
                    elif jb >= 2:
                        k = jb - 1
                        self._band(ring[(jb - 2) % 3], ring[jb % 3], k < n_bright, stride)
                self._grow(Z0, -1, T, Tlo, m1, dil)
                for p in range(N):
                    if m1[p]:
                        Mp[p] = 1
                self._grow(Z1, 1, T, Tlo, m1, dil)
                for p in range(N):
                    if m1[p]:
                        Mp[p] = 1
            for p in range(N):
                kp[p] = vd[p] and not Mp[p]
                Z0[p] = max(-Z0[p], Z1[p]) if Mp[p] else 0

    # -------------------------------------------------------------------- gain
    def gain(self, double target, double blend, double snap):
        """Per-region gain g = min(1, target / region strength), blended into the smooth field G (1 far away)."""
        cdef Py_ssize_t H = self.H, W = self.W, N = self.N, p, q, head, tail, i, j
        cdef int nr = 0, it, r
        cdef int* lb = &self.lab[0]
        cdef int* Q = &self.queue[0]
        cdef u8* Mp = &self.M[0]
        cdef u8* vd = &self.valid[0]
        cdef float* Z0 = &self.Z0[0]
        cdef float* A = &self.Z1[0]
        cdef float* T0 = &self.P0[0]
        cdef float* G = &self.G[0]
        cdef float* rg = &self.reg[0]
        cdef Py_ssize_t nreg_max = self.reg.shape[0] - 1
        cdef float a, g
        with nogil:
            memset(lb, 0, N * sizeof(int))
            for p in range(N):
                if not Mp[p] or lb[p]:
                    continue
                if nr < nreg_max:
                    nr += 1
                rg[nr] = 0
                lb[p] = nr
                head = 0
                tail = 1
                Q[0] = <int>p
                while head < tail:
                    q = Q[head]
                    head += 1
                    if Z0[q] > rg[nr]:
                        rg[nr] = Z0[q]
                    i = q // W
                    j = q - i * W
                    if i > 0 and Mp[q - W] and not lb[q - W]:
                        lb[q - W] = nr; Q[tail] = <int>(q - W); tail += 1
                    if i < H - 1 and Mp[q + W] and not lb[q + W]:
                        lb[q + W] = nr; Q[tail] = <int>(q + W); tail += 1
                    if j > 0 and Mp[q - 1] and not lb[q - 1]:
                        lb[q - 1] = nr; Q[tail] = <int>(q - 1); tail += 1
                    if j < W - 1 and Mp[q + 1] and not lb[q + 1]:
                        lb[q + 1] = nr; Q[tail] = <int>(q + 1); tail += 1
            for it in range(1, nr + 1):
                rg[it] = min(1.0, target / rg[it]) if rg[it] > 0 else 1.0
            for p in range(N):
                A[p] = 1 - rg[lb[p]] if Mp[p] else 0
            r = <int>ceil(blend)
            for it in range(r):
                memcpy(T0, A, N * sizeof(float))
                for p in range(N):
                    i = p // W
                    j = p - i * W
                    a = T0[p]
                    if i > 0 and T0[p - W] > a:
                        a = T0[p - W]
                    if i < H - 1 and T0[p + W] > a:
                        a = T0[p + W]
                    if j > 0 and T0[p - 1] > a:
                        a = T0[p - 1]
                    if j < W - 1 and T0[p + 1] > a:
                        a = T0[p + 1]
                    A[p] = a
            self._gauss(A, G, blend)
            for p in range(N):
                g = 1 - G[p]
                if Mp[p] and g > 1 - A[p]:
                    g = 1 - A[p]
                if g > 1 - snap or not vd[p]:
                    g = 1
                G[p] = g
        self.n_regions = nr

    # -------------------------------------------------------------- background
    def background(self, double sigma0, double wmin, double sd_cap):
        """Local background bg (kept pixels only, smallest sufficient sigma), kept residual r = xw - bg in Z0,
        local noise std sd (same cascade on r^2, capped at sd_cap x its kept median)."""
        cdef Py_ssize_t H = self.H, W = self.W, N = self.N, p
        cdef float* xw = &self.xw[0]
        cdef float* bg = &self.bg[0]
        cdef float* sd = &self.sd[0]
        cdef float* Z0 = &self.Z0[0]
        cdef float* Z1 = &self.Z1[0]
        cdef u8* kp = &self.keep[0]
        cdef u8* vd = &self.valid[0]
        cdef u8* need = &self.m1[0]
        cdef float* G = &self.G[0]
        cdef float med, cap
        cdef double smax = 4.0 * max(H, W)
        with nogil:
            for p in range(N):
                need[p] = vd[p] and (kp[p] or G[p] < 1)
            if self._cascade(xw, kp, bg, need, sigma0, wmin, smax, True) > 0:
                med = self._median_kept(xw, kp)
                for p in range(N):
                    if need[p] and not self.done[p]:
                        bg[p] = med
            for p in range(N):
                Z0[p] = xw[p] - bg[p] if kp[p] else 0
                Z1[p] = Z0[p] * Z0[p]
            if self._cascade(Z1, kp, sd, need, sigma0, wmin, smax, True) > 0:
                med = self._median_kept(Z1, kp)
                for p in range(N):
                    if need[p] and not self.done[p]:
                        sd[p] = med
            for p in range(N):
                sd[p] = sqrt(sd[p]) if sd[p] > 0 else 0
            cap = sd_cap * self._median_kept(sd, kp)
            for p in range(N):
                if sd[p] > cap:
                    sd[p] = cap

    def residual(self):
        """(r, keep): kept residual of the last background() and the kept mask, as (H, W) views."""
        return np.asarray(self.Z0).reshape(self.H, self.W), np.asarray(self.keep).reshape(self.H, self.W)

    # ----------------------------------------------------------------- compose
    def compose(self, float[:, ::1] x, float[:, ::1] out, float[:, ::1] h, uint64_t seed):
        """out = bg + G (x - bg) + sqrt(1 - G^2) sd n where G < 1, else x; n = white noise (seeded) convolved with
        h (K x K, centre K // 2, unit sum of squares); h of size 0 adds no noise."""
        cdef Py_ssize_t H = self.H, W = self.W, N = self.N, p, i, j, a, b, K = h.shape[0], c = h.shape[0] // 2
        cdef float* xw = &self.xw[0]
        cdef float* bg = &self.bg[0]
        cdef float* sd = &self.sd[0]
        cdef float* G = &self.G[0]
        cdef float* wn = &self.P0[0]
        cdef const float* xp = &x[0, 0]
        cdef float* op = &out[0, 0]
        cdef const float* hp = &h[0, 0] if K > 0 else NULL
        cdef uint64_t st = seed
        cdef double u1, u2, rr, nz, g
        if out.shape[0] != H or out.shape[1] != W:
            raise ValueError('out shape')
        with nogil:
            if K > 0:
                p = 0
                while p < N:
                    u1 = _unif(&st)
                    u2 = _unif(&st)
                    rr = sqrt(-2.0 * log(u1))
                    wn[p] = <float>(rr * cos(2 * M_PI * u2))
                    if p + 1 < N:
                        wn[p + 1] = <float>(rr * cos(2 * M_PI * u2 - 0.5 * M_PI))
                    p += 2
            for i in range(H):
                for j in range(W):
                    p = i * W + j
                    g = G[p]
                    if g >= 1:
                        op[p] = xp[p]
                        continue
                    nz = 0
                    if K > 0:
                        if i >= c and i - c + K <= H and j >= c and j - c + K <= W:
                            for a in range(K):
                                for b in range(K):
                                    nz += hp[a * K + b] * wn[(i + a - c) * W + j + b - c]
                        else:
                            for a in range(K):
                                for b in range(K):
                                    nz += hp[a * K + b] * wn[_refl(i + a - c, H) * W + _refl(j + b - c, W)]
                    op[p] = <float>(bg[p] + g * (xw[p] - bg[p]) + sqrt(max(1 - g * g, 0.0)) * sd[p] * nz)

    def remove_background(self, float[:, ::1] out, double sigma, bint flatten):
        """out -= masked gaussian (sigma) of out over the untouched valid pixels (G == 1); + its mean if flatten."""
        cdef Py_ssize_t N = self.N, p, n = 0
        cdef float* op = &out[0, 0]
        cdef float* P0 = &self.P0[0]
        cdef float* P1 = &self.P1[0]
        cdef float* P2 = &self.P2[0]
        cdef float* G = &self.G[0]
        cdef u8* vd = &self.valid[0]
        cdef double s = 0, B
        with nogil:
            for p in range(N):
                P0[p] = op[p] if (vd[p] and G[p] >= 1) else 0
            self._gauss(P0, P1, sigma)
            for p in range(N):
                P0[p] = 1 if (vd[p] and G[p] >= 1) else 0
            self._gauss(P0, P2, sigma)
            for p in range(N):
                if vd[p]:
                    P1[p] = P1[p] / P2[p] if P2[p] > 1e-6 else op[p]
                    s += P1[p]
                    n += 1
            B = s / n if (flatten and n > 0) else 0
            for p in range(N):
                if vd[p]:
                    op[p] = <float>(op[p] - P1[p] + B)

    def mask(self, out):
        """Outlier mask (0/1) into out, (H, W) int8."""
        cdef signed char[:, ::1] o = out
        cdef Py_ssize_t p
        cdef u8* Mp = &self.M[0]
        cdef signed char* q = &o[0, 0]
        for p in range(self.N):
            q[p] = Mp[p]

    def gain_field(self):
        return np.asarray(self.G).reshape(self.H, self.W)

    def blur(self, float[:, ::1] src, float[:, ::1] dst, double sigma):
        """dst = the workspace gaussian of src (direct kernel or three box passes, reflected borders)."""
        with nogil:
            self._gauss(&src[0, 0], &dst[0, 0], sigma)
