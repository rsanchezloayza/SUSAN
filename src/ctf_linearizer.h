/*
 * This file is part of the Substack Analysis (SUSAN) framework.
 * Copyright (c) 2018-2021 Ricardo Miguel Sanchez Loayza.
 * Max Planck Institute of Biophysics
 * Department of Structural Biology - Kudryashev Group.
 * 
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Affero General Public License as
 * published by the Free Software Foundation, either version 3 of the
 * License, or (at your option) any later version.
 * 
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Affero General Public License for more details.
 * 
 * You should have received a copy of the GNU Affero General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#ifndef CTF_LINEARIZER_H
#define CTF_LINEARIZER_H

#include "datatypes.h"
#include "particles.h"
#include "tomogram.h"
#include "stack_reader.h"
#include "gpu.h"
#include "gpu_fft.h"
#include "gpu_kernel.h"
#include "gpu_kernel_ctf.h"
#include "substack_crop.h"
#include "mrc.h"
#include "io.h"
#include "points_provider.h"
#include "svg.h"
#include "math_cpu.h"
#include "estimate_ctf_args.h"
#include <algorithm>
#include <iostream>

#include "Eigen/Dense"

/// Consecutive windows below the correlation threshold before the resolution
/// limit is declared: one dip is noise, a run of them is the real cutoff.
#define SNR_MAX_RES_RUN 3
#define ELLIPSE_FIT_ITERS 3
#define ASTIG_SIGMA       3.0     /// series astigmatism kept above this many standard errors
#define SCAN_HALF_WIDTH   2500.0f /// A, defocus scan around each start
#define SCAN_STEP         50.0f   /// A
#define PEAK_HALF_WIDTH   4       /// bins around the maximum of a linearized PS for its centroid

/// The per-projection SNR is measured over the first CTF peak, from this
/// fraction of the first zero out to the zero itself.  Anchoring to the zero
/// keeps projections comparable when the defocus changes between them.
#define SNR_BAND_INNER_FRAC 0.5f

/// Margin applied to the requested maximum defocus when framing the ellipse
/// fit report, so the outermost fit is not drawn hard against the edge.
#define SVG_DEF_MARGIN 1.2f

/// Upper bound on the fitted basis: CTF^2, its slope, and the background.
#define SNR_FIT_MAX_TERMS (SNR_BAND_BG_ORDER+3)

/// Order of the polynomial that absorbs the background inside that band.
/// Order 0 leaves the background slope in the CTF term and inverts the sign;
/// order 4 starts absorbing the CTF peak itself.
#define SNR_BAND_BG_ORDER 2

namespace CtfLin {

/// Weighted centroid and spread of p over [ix0,ix1]. A blank slice (weights summing to ~0) keeps the carried-in
/// values, so the peak tracking is not poisoned with NaN.
inline void estimate_mu_sigma(float&mu,float&sigma,const float*p,int ix0,int ix1) {
    float acc = 0, mu_ws = 0;
    for(int ix=ix0;ix<=ix1;ix++) {
        mu_ws += p[ix]*ix;
        acc   += p[ix];
    }
    if( fabsf(acc) < SUSAN_FLOAT_TOL )
        return;
    float l_mu = mu_ws/acc, l_sig = 0;
    for(int ix=ix0;ix<=ix1;ix++)
        l_sig += p[ix]*((ix-l_mu)*(ix-l_mu));
    mu    = l_mu;
    sigma = sqrtf(l_sig/acc);
}

/// Centroid (and spread) of the highest bin of p in [lo,hi] over +-PEAK_HALF_WIDTH bins, p of length m.
inline float peak_centroid(const float*p,int lo,int hi,int m,float*sigma=0) {
    int m_max = lo;
    for(int i=lo;i<=hi;i++)
        if( p[i] > p[m_max] ) m_max = i;
    float mu = m_max, sg = 0;
    estimate_mu_sigma(mu,sg,p,std::max(m_max-PEAK_HALF_WIDTH,0),std::min(m_max+PEAK_HALF_WIDTH,m-1));
    if( sigma ) *sigma = sg;
    return mu;
}

/// The defocus maps linearly onto the periodogram bin, so def_range bounds the peak search directly. An unset
/// range falls back to every bin.
inline void defocus_index_range(int&lo,int&hi,float def_min,float def_max,float lin_fpix_to_defocus,int m) {
    lo = int( floorf( def_min/lin_fpix_to_defocus ) );
    hi = int( ceilf ( def_max/lin_fpix_to_defocus ) );
    if( lo < 1 ) lo = 1;
    if( hi <= lo || hi > m-1 ) hi = m-1;
}

}

class CtfLinearizer1D{

public:
    GPU::GArrSingle  g_input;
    GPU::GArrSingle  g_linear;
    GPU::GArrSingle  g_weight;
    GPU::GArrSingle  g_bufferA;
    GPU::GArrSingle  g_bufferB;
    GPU::GArrSingle2 g_fourier;
    GPU::GArrSingle  g_power;
    GPU::GArrSingle2 g_cplxA;
    GPU::GArrSingle2 g_cplxB;

    GpuFFT::FFT1D       rfft;
    GpuFFT::FFT1D_full  fft_full;
    GpuFFT::IFFT1D_full ifft_full;

    float  *c_linear;
    float  *c_defocus;

    float N;
    float M;
    float K;

    float apix;
    float new_apix;
    float max_nyquist;
    float lin_fpix_to_defocus;

    bool  dechirp_cs;
    float dechirp_coef;

    int   log_level;

    char filename[SUSAN_FILENAME_LENGTH];

    int   def_ix_min;
    int   def_ix_max;

    CtfLinearizer1D(int gpu_ix, int n, int k, float w_target_apix=3.5f) {

        N = n;
        M = n/2 + 1;
        K = k;

        apix = 1.0;
        new_apix = w_target_apix;

        dechirp_cs   = false;
        dechirp_coef = 0.0f;

        GPU::set_device(gpu_ix);

        rfft.alloc(N,K);
        fft_full.alloc(N,K);
        ifft_full.alloc(N,K);

        g_cplxA.alloc(N*K);
        g_cplxB.alloc(N*K);

        g_power.alloc(M*K);
        g_input.alloc(M*N*K);
        g_linear.alloc(N*K);
        g_weight.alloc(N*K);
        g_bufferA.alloc(M*N*K);
        g_bufferB.alloc(M*N*K);
        g_fourier.alloc(M*K);

        c_linear  = new float[int(N*K)];
        c_defocus = new float[int(K)];
    }

    ~CtfLinearizer1D() {
        delete [] c_linear;
        delete [] c_defocus;
    }

    void load_info(ArgsCTF::Info*info,Tomogram*p_tomo) {

        float lambda = Math::get_lambda(p_tomo->KV);

        log_level   = info->log_level;

        apix = p_tomo->pix_size;
        max_nyquist = apix/new_apix;
        lin_fpix_to_defocus = 2.0f*new_apix*new_apix/lambda;

        dechirp_cs   = info->dechirp_cs;
        dechirp_coef = Math::get_dechirp_coef(lambda,p_tomo->CS,new_apix);

        CtfLin::defocus_index_range(def_ix_min,def_ix_max,info->def_min,info->def_max,lin_fpix_to_defocus,int(M));
    }

    /// Tomogram defocus from the peak of the tilt-averaged linearized PS; c_defocus: each projection's own peak.
    float get_rough_estimate(const char*out_dir,float*input) {

        preprocess(input);
        radial_average();
        calculate_power_spectrum();

        const int m = int(M);
        cudaMemcpy( (void*)c_linear, (const void*)g_power.ptr, sizeof(float)*m*int(K), cudaMemcpyDeviceToHost);
        if( log_level > 1 ) {
            sprintf(filename,"%s/ps_lin_raw.mrc",out_dir);
            Mrc::write(c_linear,m,int(K),1,filename);
        }

        std::vector<float> avg(m,0.0f);
        for(int k=0;k<K;k++)
            for(int i=def_ix_min;i<=def_ix_max;i++)
                avg[i] += c_linear[i+k*m];
        float u0 = CtfLin::peak_centroid(avg.data(),def_ix_min,def_ix_max,m);

        for(int k=0;k<K;k++)
            c_defocus[k] = lin_fpix_to_defocus*CtfLin::peak_centroid(c_linear+k*m,def_ix_min,def_ix_max,m);

        return lin_fpix_to_defocus*u0;
    }

protected:
    void preprocess(float*input) {
        int3 siz = make_int3(M,N,K);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd = GPU::calc_grid_size(blk,siz.x,siz.y,siz.z);
        cudaMemcpy( (void*)g_input.ptr, (const void*)(input), sizeof(float)*M*N*K, cudaMemcpyHostToDevice);
        float num = 0.0625f/2;
        float scl = 10.02548736875733f;
        GpuKernels::conv_gauss_1D_Y<<<grd,blk>>>(g_bufferA.ptr,g_input.ptr,num,scl,siz);
        GpuKernels::conv_gauss_1D_X<<<grd,blk>>>(g_bufferB.ptr,g_bufferA.ptr,num,scl,siz,true);
        GpuKernels::substract<<<grd,blk>>>(g_input.ptr,g_bufferB.ptr,siz);
    }

    void radial_average() {
        g_linear.clear();
        g_weight.clear();

        int3 siz_ps = make_int3(M,N,K);
        dim3 blk_ps = GPU::get_block_size_2D();
        dim3 grd_ps = GPU::calc_grid_size(blk_ps,siz_ps.x,siz_ps.y,siz_ps.z);

        GpuKernels::radial_ps_avg_linearized<<<grd_ps,blk_ps>>>(g_linear.ptr,g_weight.ptr,g_input.ptr,max_nyquist,siz_ps);

        int3 siz_rad = make_int3(N,K,1);
        dim3 blk_rad = GPU::get_block_size_2D();
        dim3 grd_rad = GPU::calc_grid_size(blk_rad,siz_rad.x,siz_rad.y,siz_rad.z);

        GpuKernels::divide<<<grd_rad,blk_rad>>>(g_linear.ptr,g_weight.ptr,siz_rad);
        GpuKernels::arr_hanning<<<grd_rad,blk_rad>>>(g_linear.ptr,siz_rad);
    }

    void calculate_power_spectrum() {
        int3 siz_rad = make_int3(M,K,1);
        dim3 blk_rad = GPU::get_block_size_2D();
        dim3 grd_rad = GPU::calc_grid_size(blk_rad,siz_rad.x,siz_rad.y,siz_rad.z);

        if( dechirp_cs ) {
            int3 siz_full = make_int3(N,K,1);
            dim3 grd_full = GPU::calc_grid_size(blk_rad,siz_full.x,siz_full.y,siz_full.z);

            GpuKernels::real_to_complex<<<grd_full,blk_rad>>>(g_cplxA.ptr,g_linear.ptr,siz_full);
            fft_full.exec(g_cplxB.ptr,g_cplxA.ptr);
            GpuKernels::analytical_signal_1D<<<grd_full,blk_rad>>>(g_cplxB.ptr,M,N,1,K);
            ifft_full.exec(g_cplxA.ptr,g_cplxB.ptr);
            GpuKernels::divide<<<grd_full,blk_rad>>>(g_cplxA.ptr,N,siz_full);
            GpuKernelsCtf::ctf_dechirp<<<grd_full,blk_rad>>>(g_cplxA.ptr,dechirp_coef,int(N),int(K));
            fft_full.exec(g_cplxB.ptr,g_cplxA.ptr);
            GpuKernels::divide<<<grd_full,blk_rad>>>(g_cplxB.ptr,N,siz_full);
            GpuKernelsCtf::load_ps_half<<<grd_rad,blk_rad>>>(g_power.ptr,g_cplxB.ptr,int(M),int(N),int(K));
            return;
        }

        rfft.exec(g_fourier.ptr,g_linear.ptr);
        GpuKernels::divide<<<grd_rad,blk_rad>>>(g_fourier.ptr,N,siz_rad);
        GpuKernels::load_ps<<<grd_rad,blk_rad>>>(g_power.ptr,g_fourier.ptr,siz_rad);
    }

};

class CtfLinearizer{

protected:
    class CtfRefiner {
    public:
        int M;
        int N;
        int K;
        float*buf_ctf;
        float*buf_corr;

        float apix;
        float lambda_pi;
        float lambda3_Cs_pi_2;
        float AC;
        float CA;

        CtfRefiner(int m, int n, int k, float apix_in, float lambda_kv, float ac, float cs) {
            M = m;
            N = n;
            K = k;
            buf_ctf    = new float[M];
            buf_corr   = new float[M];

            AC = ac;
            CA = sqrt(1.0-AC*AC);
            apix = apix_in;
            lambda_pi = lambda_kv*M_PI;
            lambda3_Cs_pi_2 = lambda_kv*lambda_kv*lambda_kv*(cs*1e7)*M_PI/2;
        }

        ~CtfRefiner() {
            delete [] buf_ctf;
            delete [] buf_corr;
        }

        void ctf_1D(float def_angs,float phase_shift_rad) {

            float df = 1.0f/(N*apix);
            float lambda_pi_def = lambda_pi*def_angs;

            for (int i=0;i<M;i++) {
                float s  = i*df;
                float s2 = s*s;
                float s4 = s2*s2;

                float gamma = lambda_pi_def*s2 - lambda3_Cs_pi_2*s4 + phase_shift_rad;
                buf_ctf[i] = -(CA*sinf(gamma)+AC*cosf(gamma));
            }
        }

    public:
        /// CTF zero n, in Fourier pixels: the radius where gamma reaches a multiple of pi, counted from the first
        /// one at least CTF_ZERO_PHASE_GAP past gamma(0) = phase (pi for phases in (-pi/4, 3pi/4]), so a phase
        /// near a multiple of pi does not put the first zero at the origin.
        /// Both the resolution estimate and the SNR band are anchored to it so
        /// that projections with different defocus are compared at equivalent
        /// positions of the CTF rather than at fixed spatial frequencies.
        int ctf_zero_fpix(float def,float phase,int n_zero) {
            float target = (float(n_zero-1) + ceilf((phase+CTF_ZERO_PHASE_GAP)/(float)M_PI))*(float)M_PI;
            for(int i=1;i<M;i++) {
                float s  = float(i)/(float(N)*apix);
                float s2 = s*s;
                float g  = lambda_pi*def*s2 - lambda3_Cs_pi_2*s2*s2 + phase;
                if( g >= target )
                    return i;
            }
            return 0;
        }
    };

public:
    float N;
    float M;
    float K;
    float R;
    float ang_step;

    float apix;
    float new_apix;
    float max_nyquist;
    float lin_fpix_to_defocus;

    int def_ix_min;
    int def_ix_max;

    float def_max_angs;

    int  log_level;
    bool est_phase_shift;
    float ph_nominal;
    float ph_series;   /// series phase shift (rad) and its robust sigma, after sweep_defocus
    float ph_sigma;
    int   n_ph_refit;  /// tilts refitted at the series phase
    bool est_initial_snr;
    bool dechirp_cs;
    float dechirp_coef;
    float res_thres;

    float   *c_ini_idx;
    float   *c_trk_idx;
    float   *c_rough_def;
    double   astig_amp_px, astig_sigma, astig_theta;
    int      astig_n;
    bool    *c_failed;
    float    def_min_angs;
    float    res_max_angs;
    uint32   astig_type;
    float   *c_prj_wgt;
    bool    *c_wide;
    double  *c_bc_sum;
    Defocus *c_estimate;

    float lambda_kv;
    float lambda_pi;
    float lambda3_Cs_pi_2;

    float CS;
    float AC;
    float CA;

    char filename[SUSAN_FILENAME_LENGTH];

    CtfLinearizer(int gpu_ix, int n, int k, float w_target_apix=3.5f, float r=90) {

        N = n;
        M = n/2 + 1;
        K = k;
        R = r;

        apix = 1.0;
        new_apix = w_target_apix;
        ang_step = M_PI/R;
        ph_nominal = 0;
        ph_series  = 0;
        ph_sigma   = 0;
        n_ph_refit = 0;

        GPU::set_device(gpu_ix);

        c_ini_idx  = new float[int(K)];
        c_trk_idx  = new float[int(K)];
        c_rough_def = new float[int(K)];
        c_failed   = new bool[int(K)];
        c_prj_wgt  = new float[int(K)];
        c_wide     = new bool[int(K)];
        c_estimate = new Defocus[int(K)];
        c_bc_sum   = new double[7*(int(M)+1)];
        memset((void*)c_estimate,0,sizeof(Defocus)*int(K));
        for(int k=0;k<int(K);k++) {
            c_prj_wgt[k] = 1.0f;
            c_wide[k]    = false;
            c_failed[k]  = false;
            c_rough_def[k] = 0;
        }
    }

    /// Rough per-projection defocus of pass 1 (sets the background width of the defocus sweep).
    void set_rough_defocus(const float*def) {
        for(int k=0;k<int(K);k++) c_rough_def[k] = fabsf(def[k]);
    }

    ~CtfLinearizer() {

        delete [] c_ini_idx;
        delete [] c_trk_idx;
        delete [] c_rough_def;
        delete [] c_failed;
        delete [] c_prj_wgt;
        delete [] c_wide;
        delete [] c_estimate;
        delete [] c_bc_sum;
    }

    void load_info(ArgsCTF::Info*info,Tomogram*p_tomo) {

        float lambda = Math::get_lambda(p_tomo->KV);

        apix = p_tomo->pix_size;
        log_level = info->log_level;
        est_phase_shift = info->est_phase_shift;
        ph_nominal      = info->ph_nominal;
        est_initial_snr = info->est_initial_snr;
        res_thres       = info->res_thres;
        max_nyquist = apix/new_apix;
        lin_fpix_to_defocus = 2.0f*new_apix*new_apix/lambda;

        def_max_angs = info->def_max;

        CtfLin::defocus_index_range(def_ix_min,def_ix_max,info->def_min,info->def_max,lin_fpix_to_defocus,int(M));

        CS = p_tomo->CS;
        AC = p_tomo->AC;
        CA = sqrt(1.0-AC*AC);
        lambda_kv = Math::get_lambda(p_tomo->KV);
        lambda_pi = lambda_kv*M_PI;
        lambda3_Cs_pi_2 = lambda_kv*lambda_kv*lambda_kv*(CS*1e7)*M_PI/2;

        def_min_angs = info->def_min;
        res_max_angs = info->res_max;
        astig_type   = info->astig_type;
        dechirp_cs   = info->dechirp_cs;
        dechirp_coef = Math::get_dechirp_coef(lambda_kv,CS,new_apix);
    }

    /// Peaks of the PS of the linearized radial profiles (g_input: the background-removed, normalized input):
    /// c_trk_idx tracked from the strongest tilt outwards, c_ini_idx each projection's own peak.
    void initial_peaks(const char*out_dir,GPU::GArrSingle&g_input) {
        const int m = int(M);
        GPU::GArrSingle g_ps;
        g_ps.alloc(m*int(K));
        radial_avg_and_power_spectrum(g_ps,g_input);

        std::vector<float> c_linear(m*int(K));
        cudaMemcpy( (void*)c_linear.data(), (const void*)g_ps.ptr, sizeof(float)*m*int(K), cudaMemcpyDeviceToHost);
        if( log_level > 1 ) {
            sprintf(filename,"%s/ps_lin_norm.mrc",out_dir);
            Mrc::write(c_linear.data(),m,int(K),1,filename,new_apix);
        }
        track_peaks_in_linear_ps(c_trk_idx,c_linear.data());
        for(int k=0;k<K;k++)
            c_ini_idx[k] = CtfLin::peak_centroid(c_linear.data()+k*m,def_ix_min,def_ix_max,m);
    }

    void process(const char*out_dir,float*input,Tomogram*p_tomo,bool is_overfocus) {

        GPU::GArrSingle  g_input;
        GPU::GArrSingle  g_linear;
        GPU::GArrSingle2 g_polar_as;
        GPU::GArrSingle2 g_analytical;
        GPU::GArrSingle  g_ps;

        g_input.alloc(M*N*K);
        g_linear.alloc(N*N*K);
        g_analytical.alloc(N*N*K);
        g_polar_as.alloc(N*R*K);
        g_ps.alloc(N*N*K);

        float*c_buffer = new float[int(fmax(2*N*N*K,N*R*K))];

        /// LOAD AND REMOVE BACKGROUND
        load_remove_bg_normalize(g_input,input);
        save_gpu_mrc(c_buffer,g_input.ptr,M,N,K,out_dir,"ctf_normalized.mrc",1);

        /// INITIAL PEAKS (ELLIPSE START, SWEEP STARTS)
        initial_peaks(out_dir,g_input);

        /// LINEARIZE IN 2D
        fully_linearize(g_linear,g_input);
        save_gpu_mrc(c_buffer,g_linear.ptr,N,N,K,out_dir,"ctf_linearized.mrc",1);

        /// CONVERT TO POLAR
        to_polar_complex(g_polar_as,g_linear);
        save_gpu_mrc(c_buffer,g_polar_as.ptr,N,R,K,out_dir,"ctf_linear_polar.mrc",2);

        /// GET THE ANALYTICAL SIGNAL AND THE ELLIPSOIDAL POWER SPECTRUM
        polar_to_analytical_signal_to_cartesian(g_analytical,g_polar_as);
        get_power_spectrum(g_ps,g_analytical);
        save_gpu_mrc(c_buffer,g_ps.ptr,N,N,K,out_dir,"ctf_ps.mrc",2);

        /// DOWNLOAD FOR ELLIPSOIDAL FITTING
        cudaMemcpy( (void*)c_buffer, (const void*)g_ps.ptr, sizeof(float)*N*N*K, cudaMemcpyDeviceToHost);
        fit_ellipsoid(c_buffer,out_dir,is_overfocus);

        /// MEAN DEFOCUS (AND PHASE SHIFT) PER PROJECTION
        GPU::GArrSingle g_1d;
        g_1d.alloc(M*N*K);
        load_remove_bg_normalize_var(g_1d,input);
        sweep_defocus(g_1d,out_dir);

        /// FAILED PER-TILT ESTIMATES: no ring band past the first zero follows the fitted CTF (max_res 0) -> prj_wgt 0.
        for(int k=0;k<K;k++) c_failed[k] = !(c_estimate[k].max_res > 0);

        /// FLAG EMPTY PROJECTIONS (blank frames in the stack)
        mark_empty_projections(input,p_tomo);

        /// INITIAL PER-PROJECTION WEIGHT FROM THE FIRST CTF PEAK
        if( est_initial_snr )
            estimate_initial_snr(input,out_dir);

        for(int k=0;k<K;k++)
            if( c_failed[k] ) c_prj_wgt[k] = 0.0f;

        /// SAVE RESULTS
        save_fitting(out_dir,c_buffer,g_input);
        save_defocus_result(out_dir);

        delete [] c_buffer;
    }

    void estimate_initial_snr(float*input,const char*out_dir) {

        /// The background is a term of the model and the denominator of the
        /// ratio, so this pass runs on the raw average, not on the
        /// background-removed one used for the defocus refinement.
        GPU::GArrSingle  g_raw;
        GPU::GArrSingle  g_acc;
        GPU::GArrSingle  g_wgt;
        GPU::GArrDefocus g_def;

        g_raw.alloc(M*N*K);
        g_acc.alloc(N*K);
        g_wgt.alloc(N*K);
        g_def.alloc(K);
        g_acc.clear();
        g_wgt.clear();

        cudaMemcpy((void*)g_raw.ptr,(const void*)input,sizeof(float)*int(M)*int(N)*int(K),cudaMemcpyHostToDevice);
        cudaMemcpy((void*)g_def.ptr,(const void*)c_estimate,sizeof(Defocus)*int(K),cudaMemcpyHostToDevice);

        dim3 blk = GPU::get_block_size_2D();
        int3 siz_ps  = make_int3(M,N,K);
        dim3 grd_ps  = GPU::calc_grid_size(blk,siz_ps);
        int3 siz_rad = make_int3(N,K,1);
        dim3 grd_rad = GPU::calc_grid_size(blk,siz_rad);

        GpuKernelsCtf::ctf_radial_normalize_and_avg<<<grd_ps,blk>>>(g_acc.ptr,g_wgt.ptr,g_raw.ptr,g_def.ptr,siz_ps);
        GpuKernels::divide<<<grd_rad,blk>>>(g_acc.ptr,g_wgt.ptr,siz_rad);

        float*c_prof = new float[int(N)*int(K)];
        cudaMemcpy((void*)c_prof,(const void*)g_acc.ptr,sizeof(float)*int(N)*int(K),cudaMemcpyDeviceToHost);
        Math::fftshift_1D_batch(c_prof,int(N),int(K));

        CtfRefiner refiner(int(M),int(N),int(K),apix,lambda_kv,AC,CS);

        for(int k=0;k<int(K);k++) {

            float def = (c_estimate[k].U+c_estimate[k].V)/2;
            def = fabsf(def);   /// overfocus stores negative defocus

            if( def < SUSAN_FLOAT_TOL ) {
                c_prj_wgt[k] = 0.0f;
                continue;
            }

            int r1 = refiner.ctf_zero_fpix(def,c_estimate[k].ph_shft,1);
            int r2 = refiner.ctf_zero_fpix(def,c_estimate[k].ph_shft,2);
            int r0 = (int)(SNR_BAND_INNER_FRAC*r1);

            if( r1 <= 0 || r1 >= int(M) || (r1-r0) < (SNR_BAND_BG_ORDER+4) ) {
                c_prj_wgt[k] = 0.0f;
                continue;
            }

            /// Two peaks whenever the second zero is inside the profile; the
            /// oscillation is what separates the signal from the background.
            /// At low defocus it falls beyond the fitted range, and the fit
            /// falls back to the first peak alone.
            c_wide[k] = ( r2 > r1 && r2 < int(M) && (r2-r0) >= (SNR_BAND_BG_ORDER+6) );
            int r_end = c_wide[k] ? r2 : r1;

            refiner.ctf_1D(def,c_estimate[k].ph_shft);
            c_prj_wgt[k] = fit_band_ssnr(c_prof+k*int(N),refiner.buf_ctf,r0,r_end,r1,c_wide[k]);
        }

        for(int k=0;k<int(K);k++)
            if( c_failed[k] ) c_prj_wgt[k] = 0.0f;
        sqrt_prj_wgt();
        normalize_prj_wgt();

        if( log_level > 0 )
            save_snr_report(out_dir);

        delete [] c_prof;
    }

    /// Least squares fit of
    ///     P(r) = (A0 + A1*t)*CTF^2(r) + sum_p b_p*t^p
    /// over [r0,r_end), with t normalized to [0,1] across that range.
    ///
    /// The amplitude slope is used only when the band spans two CTF peaks.  A
    /// single amplitude cannot match both once the envelope has decayed
    /// between them, and that mismatch is structured in r, so the background
    /// polynomial absorbs it and the estimate degrades; the slope removes it.
    /// Over one peak the slope is collinear with the polynomial and is left
    /// out.
    ///
    /// The ratio is always evaluated over the first peak, [r0,r1): the
    /// amplitude at the centre of that stretch over the mean background on it.
    float fit_band_ssnr(const float*p_prof,const float*p_ctf,int r0,int r_end,int r1,bool use_slope) {

        const int n_bg = SNR_BAND_BG_ORDER+1;
        const int nb   = 1 + (use_slope?1:0) + n_bg;
        const int i_bg = nb - n_bg;              /// first background column

        int n    = r_end-r0;
        int n_pk = r1-r0;

        if( n < nb+2 || n_pk < 2 )
            return 0.0f;

        double AtA[SNR_FIT_MAX_TERMS*SNR_FIT_MAX_TERMS];
        double Atb[SNR_FIT_MAX_TERMS];
        double basis[SNR_FIT_MAX_TERMS];

        for(int i=0;i<nb*nb;i++) AtA[i] = 0.0;
        for(int i=0;i<nb;i++)    Atb[i] = 0.0;

        for(int i=0;i<n;i++) {
            float  t  = float(i)/float(n-1);
            double c2 = p_ctf[r0+i]*p_ctf[r0+i];

            basis[0] = c2;
            if( use_slope ) basis[1] = c2*t;

            double tp = 1.0;
            for(int q=0;q<n_bg;q++) { basis[i_bg+q] = tp; tp *= t; }

            double y = p_prof[r0+i];
            for(int a=0;a<nb;a++) {
                Atb[a] += basis[a]*y;
                for(int b=0;b<nb;b++)
                    AtA[a*nb+b] += basis[a]*basis[b];
            }
        }

        /// Gauss-Jordan with partial pivoting: the system is at most 5x5.
        double sol[SNR_FIT_MAX_TERMS];
        for(int i=0;i<nb;i++) sol[i] = Atb[i];
        for(int c=0;c<nb;c++) {
            int piv = c;
            for(int rr=c+1;rr<nb;rr++)
                if( fabs(AtA[rr*nb+c]) > fabs(AtA[piv*nb+c]) ) piv = rr;
            if( fabs(AtA[piv*nb+c]) < 1e-12 ) return 0.0f;
            if( piv != c ) {
                for(int j=0;j<nb;j++) std::swap(AtA[c*nb+j],AtA[piv*nb+j]);
                std::swap(sol[c],sol[piv]);
            }
            double d = AtA[c*nb+c];
            for(int j=0;j<nb;j++) AtA[c*nb+j] /= d;
            sol[c] /= d;
            for(int rr=0;rr<nb;rr++) {
                if( rr==c ) continue;
                double f = AtA[rr*nb+c];
                for(int j=0;j<nb;j++) AtA[rr*nb+j] -= f*AtA[c*nb+j];
                sol[rr] -= f*sol[c];
            }
        }

        /// Amplitude at the centre of the first peak, background averaged on it.
        double t_mid = 0.0;
        double bg    = 0.0;
        for(int i=0;i<n_pk;i++) {
            float  t  = float(i)/float(n-1);
            double tp = 1.0, v = 0.0;
            for(int q=0;q<n_bg;q++) { v += sol[i_bg+q]*tp; tp *= t; }
            bg    += v;
            t_mid += t;
        }
        bg    /= n_pk;
        t_mid /= n_pk;

        double A = sol[0] + ( use_slope ? sol[1]*t_mid : 0.0 );

        if( bg <= 0.0 || A <= 0.0 )
            return 0.0f;

        return (float)(A/bg);
    }

    /// Capped at CTF_WGT_MAX_REL times the median of the nonzero weights (one overestimated tilt cannot set the
    /// scale of the others), then normalized to a maximum of 1.
    void normalize_prj_wgt() {
        std::vector<float> nz;
        for(int k=0;k<int(K);k++)
            if( c_prj_wgt[k] > SUSAN_FLOAT_TOL ) nz.push_back(c_prj_wgt[k]);

        if( nz.empty() ) {
            /// No usable first peak anywhere: fall back to uniform weights.
            for(int k=0;k<int(K);k++)
                c_prj_wgt[k] = 1.0f;
            return;
        }

        std::nth_element(nz.begin(),nz.begin()+nz.size()/2,nz.end());
        const float cap = CTF_WGT_MAX_REL*nz[nz.size()/2];
        float max_wgt = 0;
        for(int k=0;k<int(K);k++) {
            c_prj_wgt[k] = fminf(c_prj_wgt[k],cap);
            max_wgt = fmaxf(max_wgt,c_prj_wgt[k]);
        }
        for(int k=0;k<int(K);k++)
            c_prj_wgt[k] = c_prj_wgt[k]/max_wgt;
    }

    /// prj_w enters linearly (sum w c X / sum w c^2 and the weighted CC average); for projections normalized to
    /// unit noise the optimum is the amplitude ratio, sqrt of the power SNR that fit_band_ssnr returns.
    void sqrt_prj_wgt() {
        for(int k=0;k<int(K);k++)
            c_prj_wgt[k] = sqrtf(fmaxf(c_prj_wgt[k],0.0f));
    }

    void save_snr_report(const char*out_dir) {
        sprintf(filename,"%s/initial_snr.txt",out_dir);
        FILE*fp = fopen(filename,"w");
        fprintf(fp,"# proj   defocus    zero_1  zero_2       band_fpix   mode   max_res     prj_wgt\n");
        CtfRefiner refiner(int(M),int(N),int(K),apix,lambda_kv,AC,CS);
        for(int k=0;k<int(K);k++) {
            float def = (c_estimate[k].U+c_estimate[k].V)/2;
            def = fabsf(def);
            int r1 = (def>SUSAN_FLOAT_TOL) ? refiner.ctf_zero_fpix(def,c_estimate[k].ph_shft,1) : 0;
            int r2 = (def>SUSAN_FLOAT_TOL) ? refiner.ctf_zero_fpix(def,c_estimate[k].ph_shft,2) : 0;
            int r0 = (int)(SNR_BAND_INNER_FRAC*r1);
            fprintf(fp,"%6d  %10.1f  %6d  %6d   %6d-%-6d  %6s  %8.2f  %10.6f\n",
                    k,def,r1,r2,r0,(c_wide[k]?r2:r1),(c_wide[k]?"2peak":"1peak"),
                    c_estimate[k].max_res,c_prj_wgt[k]);
        }
        fclose(fp);
    }

    /// A blank frame in the stack yields an all-zero averaged power spectrum
    /// slice.  Its defocus is only a carried-over neighbour estimate, so we
    /// flag it as invalid (score=0, max_res=0).  max_res=0 is already treated
    /// as "excluded" by the reconstruction/aligner band-pass setup.
    void mark_empty_projections(const float*input,Tomogram*p_tomo) {
        long slice = (long)M*(long)N;
        for(int k=0;k<K;k++) {
            const float*p_slice = input + (long)k*slice;
            double acc = 0.0;
            for(long i=0;i<slice;i++)
                acc += fabs(p_slice[i]);
            if( acc < SUSAN_FLOAT_TOL ) {
                /// Disable the projection: zero its weight and its (otherwise
                /// NaN / meaningless carried-over) defocus estimate.
                p_tomo->w[k] = 0.0f;
                c_estimate[k].U       = 0.0f;
                c_estimate[k].V       = 0.0f;
                c_estimate[k].angle   = 0.0f;
                c_estimate[k].ph_shft = 0.0f;
                c_estimate[k].Bfactor = 0.0f;
                c_estimate[k].ExpFilt = 0.0f;
                c_estimate[k].max_res = 0.0f;
                c_estimate[k].score   = 0.0f;
                c_prj_wgt[k]          = 0.0f;
            }
        }
    }


    /// mean U, V and the standard deviation of the mean defocus over the projections with weight
    void summary(float&du,float&dv,float&spread) {
        double su=0, sv=0, sd=0, sd2=0;
        int n = 0;
        for(int k=0;k<K;k++) {
            if( !(c_prj_wgt[k] > 0) ) continue;
            double d = 0.5*(c_estimate[k].U+c_estimate[k].V);
            su += c_estimate[k].U; sv += c_estimate[k].V; sd += d; sd2 += d*d; n++;
        }
        du = dv = spread = 0;
        if( n > 0 ) {
            du = su/n; dv = sv/n;
            spread = sqrt(fmax(sd2/n - (sd/n)*(sd/n),0.0));
        }
    }

protected:
    void save_cpu_mrc(single*p_cpu,const int m,const int n,const int k,const char*out_dir,const char*name,const int req_verb) {
        if( log_level >= req_verb ) {
            sprintf(filename,"%s/%s",out_dir,name);
            Mrc::write(p_cpu,m,n,k,filename);
        }
    }

    /// The downloads are skipped when the file is not written (c_buffer is scratch).
    void save_gpu_mrc(single*p_cpu,const single*p_gpu,const int m,const int n,const int k,const char*out_dir,const char*name,const int req_verb) {
        if( log_level < req_verb ) return;
        cudaMemcpy((void*)p_cpu, (const void*)p_gpu, sizeof(float)*m*n*k, cudaMemcpyDeviceToHost);
        save_cpu_mrc(p_cpu,m,n,k,out_dir,name,req_verb);
    }

    void save_gpu_mrc(single*p_cpu,const float2*p_gpu,const int m,const int n,const int k,const char*out_dir,const char*name,const int req_verb,bool save_real=true) {
        if( log_level < req_verb ) return;
        cudaMemcpy((void*)p_cpu, (const void*)p_gpu, sizeof(float2)*m*n*k, cudaMemcpyDeviceToHost);
        const int off = save_real ? 0 : 1;
        for(int i=0;i<(m*n*k);i++)
            p_cpu[i] = p_cpu[2*i+off];
        save_cpu_mrc(p_cpu,m,n,k,out_dir,name,req_verb);
    }

    /// Peak of each projection tracked from the strongest tilt outwards: the window starts at the peak of the
    /// tilt average (+-3 sigma, widened to include the last tracked position) and follows the centroid.
    void track_peaks_in_linear_ps(float*out,const float*c_linear) {
        const int m = int(M);
        std::vector<float> avg(m,0.0f);
        float max_val = 0;
        int k0 = 0;
        for(int k=0;k<K;k++)
            for(int i=def_ix_min;i<=def_ix_max;i++) {
                if( c_linear[i+k*m] > max_val ) {
                    max_val = c_linear[i+k*m];
                    k0 = k;
                }
                avg[i] += c_linear[i+k*m];
            }
        float s0 = 0;
        float u0 = CtfLin::peak_centroid(avg.data(),def_ix_min,def_ix_max,m,&s0);

        for(int dir=1;dir>=-1;dir-=2) {
            float u = u0, s = s0;
            for(int k=(dir>0)?k0:k0-1; k>=0 && k<K; k+=dir) {
                int P = int(ceilf(3*s));
                int ix0 = std::max(int(fminf(u0,u))-P,0);
                int ix1 = std::min(int(fmaxf(u0,u))+P,m-1);
                CtfLin::estimate_mu_sigma(u,s,c_linear+k*m,ix0,ix1);
                out[k] = u;
            }
        }
    }

    void radial_avg_and_power_spectrum(GPU::GArrSingle&g_ps,GPU::GArrSingle&g_input) {
        GPU::GArrSingle  g_acc;
        GPU::GArrSingle  g_wgt;
        GPU::GArrSingle2 g_fou;
        g_acc.alloc(N*K);
        g_wgt.alloc(N*K);
        g_fou.alloc(M*K);

        GpuFFT::FFT1D rfft;
        rfft.alloc(N,K);

        g_acc.clear();
        g_wgt.clear();

        dim3 blk = GPU::get_block_size_2D();

        int3 siz_ps = make_int3(M,N,K);
        dim3 grd_ps = GPU::calc_grid_size(blk,siz_ps);

        GpuKernels::radial_ps_avg_linearized<<<grd_ps,blk>>>(g_acc.ptr,g_wgt.ptr,g_input.ptr,max_nyquist,siz_ps);

        int3 siz_rad = make_int3(N,K,1);
        dim3 grd_rad = GPU::calc_grid_size(blk,siz_rad);

        GpuKernels::divide<<<grd_rad,blk>>>(g_acc.ptr,g_wgt.ptr,siz_rad);
        GpuKernels::arr_hanning<<<grd_rad,blk>>>(g_acc.ptr,siz_rad);

        /// CALCULATE POWER SPECTRUM AND DOWNLOAD TO CPU
        int3 siz_lin = make_int3(M,K,1);
        dim3 grd_lin = GPU::calc_grid_size(blk,siz_lin);

        if( dechirp_cs ) {
            GPU::GArrSingle2    g_cplxA;
            GPU::GArrSingle2    g_cplxB;
            GpuFFT::FFT1D_full  fft_full;
            GpuFFT::IFFT1D_full ifft_full;

            g_cplxA.alloc(N*K);
            g_cplxB.alloc(N*K);
            fft_full.alloc(N,K);
            ifft_full.alloc(N,K);

            GpuKernels::real_to_complex<<<grd_rad,blk>>>(g_cplxA.ptr,g_acc.ptr,siz_rad);
            fft_full.exec(g_cplxB.ptr,g_cplxA.ptr);
            GpuKernels::analytical_signal_1D<<<grd_rad,blk>>>(g_cplxB.ptr,M,N,1,K);
            ifft_full.exec(g_cplxA.ptr,g_cplxB.ptr);
            GpuKernels::divide<<<grd_rad,blk>>>(g_cplxA.ptr,N,siz_rad);
            GpuKernelsCtf::ctf_dechirp<<<grd_rad,blk>>>(g_cplxA.ptr,dechirp_coef,int(N),int(K));
            fft_full.exec(g_cplxB.ptr,g_cplxA.ptr);
            GpuKernels::divide<<<grd_rad,blk>>>(g_cplxB.ptr,N,siz_rad);
            GpuKernelsCtf::load_ps_half<<<grd_lin,blk>>>(g_ps.ptr,g_cplxB.ptr,int(M),int(N),int(K));
            return;
        }

        rfft.exec(g_fou.ptr,g_acc.ptr);
        GpuKernels::divide<<<grd_lin,blk>>>(g_fou.ptr,N,siz_lin);
        GpuKernels::load_ps<<<grd_lin,blk>>>(g_ps.ptr,g_fou.ptr,siz_lin);
    }

    void load_remove_bg_normalize(GPU::GArrSingle&rslt,float*input) {

        GPU::GArrSingle g_bufferA;
        GPU::GArrSingle g_bufferB;
        g_bufferA.alloc(M*N*K);
        g_bufferB.alloc(M*N*K);

        cudaMemcpy( (void*)rslt.ptr, (const void*)(input), sizeof(float)*M*N*K, cudaMemcpyHostToDevice);

        int3 siz = make_int3(M,N,K);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd = GPU::calc_grid_size(blk,siz.x,siz.y,siz.z);
        float num = 0.0625f/2;
        float scl = 10.02548736875733f;

        GpuKernels::conv_gauss_1D_Y<<<grd,blk>>>(g_bufferA.ptr,rslt.ptr,num,scl,siz);
        GpuKernels::conv_gauss_1D_X<<<grd,blk>>>(g_bufferB.ptr,g_bufferA.ptr,num,scl,siz,true);
        GpuKernels::substract<<<grd,blk>>>(rslt.ptr,g_bufferB.ptr,siz);
        g_bufferA.clear();
        g_bufferB.clear();
        GpuKernels::get_avg_std<<<grd,blk>>>(g_bufferA.ptr,g_bufferB.ptr,rslt.ptr,siz);
        GpuKernels::zero_avg_one_std<<<grd,blk>>>(rslt.ptr,g_bufferA.ptr,g_bufferB.ptr,siz);
    }

    /// Input of the defocus sweep: 2D background removal with sigma = P1/3.5 per projection, P1 the Thon ring period
    /// at the first zero (s1/2 in frequency, s1 = 1/sqrt(lambda d), d the rough defocus of pass 1), then zero mean and
    /// unit std per slice. The ellipse keeps the sigma-4 px removal of load_remove_bg_normalize.
    void load_remove_bg_normalize_var(GPU::GArrSingle&rslt,float*input) {
        GPU::GArrSingle g_bufferA;
        GPU::GArrSingle g_bufferB;
        GPU::GArrSingle g_sigma;
        g_bufferA.alloc(M*N*K);
        g_bufferB.alloc(M*N*K);
        g_sigma.alloc(K);

        std::vector<float> d((size_t)K), pos;
        for(int k=0;k<K;k++) { d[k] = c_rough_def[k]; if( d[k] > 0 ) pos.push_back(d[k]); }
        float d_med = 20000.0f;
        if( !pos.empty() ) { std::sort(pos.begin(),pos.end()); d_med = (pos.size()%2) ? pos[pos.size()/2] : 0.5f*(pos[pos.size()/2-1]+pos[pos.size()/2]); }
        std::vector<float> sig((size_t)K);
        for(int k=0;k<K;k++) {
            double dk = (d[k] > 0) ? d[k] : d_med;
            double s1 = 1.0/sqrt((double)lambda_kv*dk);
            sig[k] = fmaxf(roundf(float(s1/2*double(N)*apix/3.5*2))/2,1.0f);
        }
        cudaMemcpy( (void*)g_sigma.ptr, (const void*)sig.data(), sizeof(float)*int(K), cudaMemcpyHostToDevice);
        cudaMemcpy( (void*)rslt.ptr, (const void*)(input), sizeof(float)*M*N*K, cudaMemcpyHostToDevice);

        int3 siz = make_int3(M,N,K);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd = GPU::calc_grid_size(blk,siz.x,siz.y,siz.z);
        GpuKernels::conv_gauss_1D_Y_var<<<grd,blk>>>(g_bufferA.ptr,rslt.ptr,g_sigma.ptr,siz);
        GpuKernels::conv_gauss_1D_X_var<<<grd,blk>>>(g_bufferB.ptr,g_bufferA.ptr,g_sigma.ptr,siz);
        GpuKernels::substract<<<grd,blk>>>(rslt.ptr,g_bufferB.ptr,siz);
        g_bufferA.clear();
        g_bufferB.clear();
        GpuKernels::get_avg_std<<<grd,blk>>>(g_bufferA.ptr,g_bufferB.ptr,rslt.ptr,siz);
        GpuKernels::zero_avg_one_std<<<grd,blk>>>(rslt.ptr,g_bufferA.ptr,g_bufferB.ptr,siz);
    }

    /// Mean over i in [i0,i1] of the correlation of raw and CTF^2(def,phase) in the window i +- hw, both detrended by
    /// a line (c_out[i]: the correlations). CTF^2 = sin^2(gamma + atan2(AC,CA)) = (1 - cos(2 gamma + 2 atan2(AC,CA)))/2
    /// is evaluated once per sample and the window sums come from prefix sums (c_bc_sum, 7 x (M+1)).
    double band_corr(CtfRefiner&ref,const float*raw,double def,double phase,int i0,int i1,double*c_out=0) {
        int hw = int(M)/12; if( hw < 4 ) hw = 4;
        int n = 2*hw+1;
        if( i0 < hw ) i0 = hw;
        if( i1 > int(M)-hw-1 ) i1 = int(M)-hw-1;
        if( i1 < i0 ) return -2.0;
        double tt = 0;
        for(int j=0;j<n;j++) { double t = double(j)/(n-1)-0.5; tt += t*t; }
        double df = 1.0/(double(N)*apix);
        double dn = 1.0/(n-1);
        const int L = int(M)+1;
        double*P = c_bc_sum;
        int m0 = i0-hw, m1 = i1+hw;
        const double ph2 = 2*(phase + atan2((double)ref.AC,(double)ref.CA));
        double a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0;
        for(int q=0;q<7;q++) P[q*L+m0] = 0;
        for(int m=m0;m<=m1;m++) {
            double s = m*df, s2 = s*s;
            double g2 = 2*((double)ref.lambda_pi*def*s2 - (double)ref.lambda3_Cs_pi_2*s2*s2);
            double x = 0.5 - 0.5*cos(g2 + ph2), y = raw[m];
            a0 += x; a1 += y; a2 += x*x; a3 += y*y; a4 += x*y; a5 += m*x; a6 += m*y;
            P[m+1] = a0; P[L+m+1] = a1; P[2*L+m+1] = a2; P[3*L+m+1] = a3; P[4*L+m+1] = a4; P[5*L+m+1] = a5; P[6*L+m+1] = a6;
        }
        double acc = 0;
        for(int i=i0;i<=i1;i++) {
            int l = i-hw, r = i+hw+1;
            double S[7];
            for(int q=0;q<7;q++) S[q] = P[q*L+r]-P[q*L+l];
            double mx = S[0]/n, my = S[1]/n;
            double tx = (S[5]-i*S[0])*dn/tt, ty = (S[6]-i*S[1])*dn/tt;
            double sxx = S[2]-n*mx*mx-tt*tx*tx;
            double syy = S[3]-n*my*my-tt*ty*ty;
            double sxy = S[4]-n*mx*my-tt*tx*ty;
            double c = (sxx > 0 && syy > 0) ? sxy/sqrt(sxx*syy) : 0;
            if( c_out ) c_out[i] = c;
            acc += c;
        }
        return acc/(i1-i0+1);
    }

    /// Highest frequency at which the fitted CTF still explains the profile: walking out from the first zero, the
    /// last window whose band_corr correlation is above res_thres before SNR_MAX_RES_RUN windows below it.
    /// ref.buf_ctf and ref.buf_corr keep the CTF and the correlations for the report.
    int max_fpix(CtfRefiner&ref,const float*raw,float def,float phase,double*cbuf) {
        int hw = int(M)/12; if( hw < 4 ) hw = 4;
        ref.ctf_1D(def,phase);
        std::fill(cbuf,cbuf+int(M),0.0);
        band_corr(ref,raw,def,phase,hw,int(M)-hw-1,cbuf);
        for(int i=0;i<int(M);i++) ref.buf_corr[i] = float(cbuf[i]);
        int last_pass = 0, n_fail = 0;
        for(int i=std::max(ref.ctf_zero_fpix(def,phase,1),hw);i<int(M)-hw;i++) {
            if( cbuf[i] > res_thres ) { last_pass = i; n_fail = 0; }
            else if( ++n_fail >= SNR_MAX_RES_RUN ) break;
        }
        return last_pass;
    }

    /// Mean defocus (and phase shift) per projection, low to high frequency: the local ring correlation averaged over
    /// the first rings (first to third zero) is scanned over +-SCAN_HALF_WIDTH around the ellipse mean defocus and the
    /// tracked start (SCAN_STEP), and with est_phase_shift over the phase in [nominal - pi/2, nominal + pi/2) (0.1 rad;
    /// CTF^2 cannot tell phase and phase + pi apart, the nominal picks the one with the right CTF sign; without it
    /// the phase is the nominal); then the band is extended
    /// outward while the correlation at the optimum stays > 0.3 (3 windows below it end it; not past res_max) and
    /// (d, phase) are re-scanned on it (+-500 A in 10 A, +-0.15 rad in 0.01 rad); twice. max_res at the result.
    void sweep_defocus(GPU::GArrSingle&g_1d,const char*out_dir) {
        GPU::GArrSingle  g_acc, g_wgt, g_blr;
        GPU::GArrDefocus g_def;
        g_blr.alloc(M*N*K);
        g_acc.alloc(N*K);
        g_wgt.alloc(N*K);
        g_def.alloc(K);
        g_acc.clear();
        g_wgt.clear();
        float*c_raw = new float[int(N*K)];
        cudaMemcpy((void*)g_def.ptr, (const void*)c_estimate, sizeof(Defocus)*int(K), cudaMemcpyHostToDevice);
        dim3 blk = GPU::get_block_size_2D();
        int3 siz_ps = make_int3(M,N,K);
        dim3 grd_ps = GPU::calc_grid_size(blk,siz_ps);
        int3 siz_rad = make_int3(N,K,1);
        dim3 grd_rad = GPU::calc_grid_size(blk,siz_rad);
        GpuKernels::conv_gaussian<<<grd_ps,blk>>>(g_blr.ptr,g_1d.ptr,0.5000,6.2831,siz_ps);
        GpuKernelsCtf::ctf_radial_normalize_and_avg<<<grd_ps,blk>>>(g_acc.ptr,g_wgt.ptr,g_blr.ptr,g_def.ptr,siz_ps);
        GpuKernels::divide<<<grd_rad,blk>>>(g_acc.ptr,g_wgt.ptr,siz_rad);
        cudaMemcpy((void*)c_raw, (const void*)g_acc.ptr, sizeof(float)*int(N)*int(K), cudaMemcpyDeviceToHost);
        Math::fftshift_1D_batch(c_raw,int(N),int(K));

        CtfRefiner ref(int(M),int(N),int(K),apix,lambda_kv,AC,CS);
        int hw = int(M)/12; if( hw < 4 ) hw = 4;
        int cap = int(double(N)*apix/res_max_angs);
        float lo = (def_min_angs > 0) ? fmaxf(def_min_angs,SCAN_STEP) : SCAN_STEP;
        float hi = (def_max_angs > def_min_angs) ? def_max_angs : 1e9f;
        std::vector<double> cbuf(int(M),0.0);
        if( log_level > 0 ) {
            sprintf(filename,"%s/ctf_radial_fit",out_dir);
            IO::create_dir(filename);
        }
        /// Defocus and phase of projection k: phase free in [nominal - pi/2, nominal + pi/2) or fixed at ph_fix.
        auto fit = [&](int k,bool ph_free,double ph_fix,double&d,double&ph,double&best) {
            const float*raw = c_raw + k*int(N);
            float ini = (c_estimate[k].U+c_estimate[k].V)/2;
            double sgn = (ini < 0) ? -1.0 : 1.0;
            double starts[2] = { fabs(ini), double(lin_fpix_to_defocus)*c_trk_idx[k] };
            std::vector<double> grid;
            for(int c=0;c<2;c++) {
                if( !(starts[c] > 0) ) continue;
                for(double x=starts[c]-SCAN_HALF_WIDTH; x<=starts[c]+SCAN_HALF_WIDTH+SCAN_STEP/2; x+=SCAN_STEP)
                    if( x >= lo && x <= hi ) grid.push_back(round(x*1000)/1000);
            }
            std::sort(grid.begin(),grid.end());
            grid.erase(std::unique(grid.begin(),grid.end()),grid.end());
            if( grid.empty() ) grid.push_back(fmax(starts[0],(double)lo));
            const double ph_lo = double(ph_nominal) - 0.5*M_PI;
            int n_ph = ph_free ? 32 : 1;
            best = -3; d = grid[0]; ph = ph_fix;
            for(int ip=0;ip<n_ph;ip++) {
                double p0 = ph_free ? ph_lo + 0.1*ip : ph_fix;
                for(double x : grid) {
                    int i0 = ref.ctf_zero_fpix(float(x),float(p0),1);
                    int i3 = std::max(ref.ctf_zero_fpix(float(x),float(p0),3),std::max(i0,hw)+4);
                    double v = band_corr(ref,raw,sgn*x,p0,std::max(i0,hw),std::min(i3,cap));
                    if( v > best ) { best = v; d = x; ph = p0; }
                }
            }
            for(int pass=0;pass<2;pass++) {
                int i0 = std::max(ref.ctf_zero_fpix(float(d),float(ph),1),hw);
                std::fill(cbuf.begin(),cbuf.end(),0.0);
                band_corr(ref,raw,sgn*d,ph,hw,int(M)-hw-1,cbuf.data());
                int end = i0, fails = 0;
                for(int i=i0;i<=int(M)-hw-1;i++) {
                    if( i > cap ) break;
                    if( cbuf[i] > 0.3 ) { end = i; fails = 0; }
                    else if( ++fails >= 3 ) break;
                }
                end = std::min(std::max(end,ref.ctf_zero_fpix(float(d),float(ph),3)),cap);
                best = -3;
                double bd = d, bp = ph;
                int np = ph_free ? 31 : 1;
                for(int ip=0;ip<np;ip++) {
                    double p0 = ph_free ? ph - 0.15 + 0.01*ip : ph_fix;
                    for(double x=d-500; x<=d+500+5; x+=10) {
                        if( x < lo ) continue;
                        int j0 = std::max(ref.ctf_zero_fpix(float(x),float(p0),1),hw);
                        double v = band_corr(ref,raw,sgn*x,p0,j0,end);
                        if( v > best ) { best = v; bd = x; bp = p0; }
                    }
                }
                d = bd; ph = bp;
            }
            if( ph_free )
                ph = ph_lo + fmod(fmod(ph-ph_lo,M_PI)+M_PI,M_PI);
        };

        /// Phase difference modulo pi (CTF^2 cannot tell phase and phase + pi apart), in [-pi/2, pi/2].
        auto wrap = [](double x) { return x - M_PI*round(x/M_PI); };

        const int nK = int(K);
        std::vector<double> f_d(nK), f_ph(nK), f_sc(nK);
        for(int k=0;k<int(K);k++)
            fit(k,est_phase_shift,double(ph_nominal),f_d[k],f_ph[k],f_sc[k]);

        /// Series phase: the phases of the valid tilts scatter around one value (no phase plate) or drift slowly (phase
        /// plate); median around the circular mean of the doubled angles, robust sigma from the MAD. A tilt beyond
        /// CTF_PH_OUTLIER_K sigmas traded its phase against the defocus: refitted with the phase at the series value.
        ph_series = ph_nominal; ph_sigma = 0; n_ph_refit = 0;
        if( est_phase_shift ) {
            double sx = 0, sy = 0;
            std::vector<double> dev;
            for(int k=0;k<int(K);k++) {
                if( f_sc[k] <= 0 ) continue;
                sx += cos(2*f_ph[k]); sy += sin(2*f_ph[k]);
            }
            double m = 0.5*atan2(sy,sx);
            for(int k=0;k<int(K);k++)
                if( f_sc[k] > 0 ) dev.push_back(wrap(f_ph[k]-m));
            if( int(dev.size()) >= CTF_PH_MIN_TILTS ) {
                std::nth_element(dev.begin(),dev.begin()+dev.size()/2,dev.end());
                double ph_s = m + dev[dev.size()/2];
                dev.clear();
                for(int k=0;k<int(K);k++)
                    if( f_sc[k] > 0 ) dev.push_back(fabs(wrap(f_ph[k]-ph_s)));
                std::nth_element(dev.begin(),dev.begin()+dev.size()/2,dev.end());
                double sigma = fmax(1.4826*dev[dev.size()/2],double(CTF_PH_SIGMA_MIN));
                const double ph_lo = double(ph_nominal) - 0.5*M_PI;
                ph_s = ph_lo + fmod(fmod(ph_s-ph_lo,M_PI)+M_PI,M_PI);
                for(int k=0;k<int(K);k++) {
                    if( fabs(wrap(f_ph[k]-ph_s)) > CTF_PH_OUTLIER_K*sigma ) {
                        fit(k,false,ph_s,f_d[k],f_ph[k],f_sc[k]);
                        n_ph_refit++;
                    }
                }
                ph_series = float(ph_s);
                ph_sigma  = float(sigma);
            }
        }

        std::vector<float> p_tmp((size_t)M);
        for(int k=0;k<int(K);k++) {
            const float*raw = c_raw + k*int(N);
            float ini = (c_estimate[k].U+c_estimate[k].V)/2;
            double sgn = (ini < 0) ? -1.0 : 1.0;
            double d = f_d[k];
            float dd = float(sgn*d) - ini;
            c_estimate[k].U += dd;
            c_estimate[k].V += dd;
            c_estimate[k].ph_shft = float(f_ph[k]);
            c_estimate[k].score   = float(f_sc[k]);
            c_estimate[k].Bfactor = 0.0f;
            c_estimate[k].ExpFilt = 0.0f;
            int max_fpix = this->max_fpix(ref,raw,float(sgn*d),c_estimate[k].ph_shft,cbuf.data());
            c_estimate[k].max_res = (max_fpix>0) ? N*apix/max_fpix : 0.0f;
            if( log_level > 0 ) {
                sprintf(filename,"%s/ctf_radial_fit/projection_%02d.svg",out_dir,k);
                SvgCtf svg_ctf(filename,apix);
                svg_ctf.create_grid(0.0f,float(max_fpix),int(N));
                for(int i=0;i<int(M);i++) p_tmp[i] = ref.buf_corr[i];
                svg_ctf.add_est(p_tmp.data(),int(M),true);
                for(int i=0;i<int(M);i++) p_tmp[i] = ref.buf_ctf[i]*ref.buf_ctf[i];
                svg_ctf.add_fit(p_tmp.data(),int(M));
                for(int i=0;i<int(M);i++) p_tmp[i] = fminf( fmaxf(raw[i]+0.5,0),1.0f);
                svg_ctf.add_avg(p_tmp.data(),int(M));
                svg_ctf.add_corr(ref.buf_corr,int(M),res_thres);
                svg_ctf.create_legend();
                svg_ctf.create_title(k,float(sgn*d));
            }
        }
        delete [] c_raw;
    }

    void fully_linearize(GPU::GArrSingle&rslt,GPU::GArrSingle&hermitian_input) {
        GPU::GArrSingle g_acc;
        GPU::GArrSingle g_wgt;
        GPU::GArrSingle g_tmp;

        g_acc.alloc(N*N*K);
        g_wgt.alloc(N*N*K);

        g_acc.clear();
        g_wgt.clear();

        dim3 blk = GPU::get_block_size_2D();

        int3 siz_hermitian = make_int3(M,N,K);
        dim3 grd_hermitian = GPU::calc_grid_size(blk,siz_hermitian);

        int3 siz_full = make_int3(N,N,K);
        dim3 grd_full = GPU::calc_grid_size(blk,siz_full);

        GpuKernelsCtf::ctf_linearize_ps<<<grd_hermitian,blk>>>(g_acc.ptr,g_wgt.ptr,hermitian_input.ptr,apix,new_apix,siz_hermitian);

        GpuKernels::divide<<<grd_full,blk>>>(g_acc.ptr,g_wgt.ptr,siz_full);
        GpuKernels::stk_hanning<<<grd_full,blk>>>(g_acc.ptr,siz_full);
        GpuKernels::stk_medfilt_k3<<<grd_full,blk>>>(rslt.ptr,g_acc.ptr,siz_full);
    }

    void to_polar_complex(GPU::GArrSingle2&polar_complex,GPU::GArrSingle&input) {
        dim3 blk = GPU::get_block_size_2D();
        int3 siz = make_int3(N,R,K);
        dim3 grd = GPU::calc_grid_size(blk,siz);
        int3 siz_input = make_int3(N,N,K);
        GpuKernels::to_polar_complex<<<grd,blk>>>(polar_complex.ptr,input.ptr,ang_step,siz_input,siz);
    }

    void polar_to_analytical_signal_to_cartesian(GPU::GArrSingle2&stk_complex,GPU::GArrSingle2&polar_complex) {
        GPU::GArrSingle2    g_fourier;
        GpuFFT::FFT1D_full  fft;
        GpuFFT::IFFT1D_full ifft;

        g_fourier.alloc(N*R*K);
        fft.alloc(N,R*K);
        ifft.alloc(N,R*K);

        dim3 blk = GPU::get_block_size_2D();

        int3 siz_polar = make_int3(N,R*K,1);
        dim3 grd_polar = GPU::calc_grid_size(blk,siz_polar);

        int3 siz_cart = make_int3(N,N,K);
        dim3 grd_cart = GPU::calc_grid_size(blk,siz_cart);

        fft.exec(g_fourier.ptr,polar_complex.ptr);
        GpuKernels::analytical_signal_1D<<<grd_polar,blk>>>(g_fourier.ptr,M,N,R,K);
        ifft.exec(polar_complex.ptr,g_fourier.ptr);
        GpuKernels::divide<<<grd_polar,blk>>>(polar_complex.ptr,N,siz_polar);
        if( dechirp_cs )
            GpuKernelsCtf::ctf_dechirp<<<grd_polar,blk>>>(polar_complex.ptr,dechirp_coef,int(N),int(R*K));
        GpuKernels::polar_to_cart_complex<<<grd_cart,blk>>>(stk_complex.ptr,polar_complex.ptr,ang_step,N,R,K);

    }

    void get_power_spectrum(GPU::GArrSingle&g_ps,GPU::GArrSingle2&stk_complex,int scale=2) {

        GPU::GArrSingle2   g_pad;
        GPU::GArrSingle2   g_fourier;
        GPU::GArrSingle    g_bufferA;
        GPU::GArrSingle    g_bufferB;
        GPU::GArrSingle    g_bufferC;
        GpuFFT::FFT2D_full fft2;

        dim3 blk = GPU::get_block_size_2D();

        int3 siz_raw = make_int3(N,N,K);
        dim3 grd_raw = GPU::calc_grid_size(blk,siz_raw);

        int3 siz_pad = make_int3(scale*N,scale*N,K);
        dim3 grd_pad = GPU::calc_grid_size(blk,siz_pad);

        g_pad.alloc(scale*scale*N*N*K);
        g_bufferA.alloc(scale*scale*N*N*K);
        g_bufferB.alloc(scale*scale*N*N*K);
        g_bufferC.alloc(scale*scale*N*N*K);
        g_fourier.alloc(scale*scale*N*N*K);
        fft2.alloc(scale*N,scale*N,K);

        int  padding = ((int)(scale*N-N))/2;
        int3 half_pad;
        half_pad.x = padding;
        half_pad.y = padding;
        half_pad.z = 0;

        g_pad.clear();
        GpuKernels::load_pad<<<grd_raw,blk>>>(g_pad.ptr,stk_complex.ptr,half_pad,siz_raw,siz_pad);

        fft2.exec(g_fourier.ptr,g_pad.ptr);

        GpuKernels::load_ps<<<grd_pad,blk>>>(g_bufferC.ptr,g_fourier.ptr,siz_pad);
        GpuKernels::divide<<<grd_pad,blk>>>(g_bufferC.ptr,scale*scale*N*N,siz_pad);
        GpuKernels::fftshift2D<<<grd_pad,blk>>>(g_bufferC.ptr,siz_pad);

        /*
        import numpy as np
        from scipy.ndimage import convolve

        cc = np.zeros((31,31))
        cc[15,15] = 1

        sigma = 4
        t   = np.arange(-15,16)
        num = 1/(2*(sigma**2))
        wx  = np.exp(-num*t*t)[:,np.newaxis]
        wy  = wx.T
        est = convolve(convolve(cc,wx),wy)
        print('num',num)
        print('scl',np.sqrt(est.sum()))
        */

        float num = 0.03125;
        float scl = 10.025487368757329f;

        GpuKernels::conv_gauss_1D_Y<<<grd_pad,blk>>>(g_bufferA.ptr,g_bufferC.ptr,num,scl,siz_pad);
        GpuKernels::conv_gauss_1D_X<<<grd_pad,blk>>>(g_bufferB.ptr,g_bufferA.ptr,num,scl,siz_pad,false);
        GpuKernels::substract<<<grd_pad,blk>>>(g_bufferC.ptr,g_bufferB.ptr,siz_pad);

        GpuKernels::remove_pad_stk<<<grd_raw,blk>>>(g_ps.ptr,g_bufferC.ptr,padding,siz_raw,siz_pad);

    }

    /// Ring radius of the current estimate in direction ix: m + (U-V)/2 cos 2(theta - angle) (fit_harmonic_series).
    float ring_radius(int ix,int k) {
        float a = (ang_step*ix) - c_estimate[k].angle;
        return (c_estimate[k].U+c_estimate[k].V)/2 + (c_estimate[k].U-c_estimate[k].V)/2*cosf(2*a);
    }

    float sample_peak(int ix,int k,float*p_frame,float search_range=3) {
        int   n = (int)N;
        float rad = ring_radius(ix,k);
        float rad_min = rad - search_range;
        float rad_max = rad + search_range;

        float num=0;
        float den=0;
        float ca = cosf(ang_step*ix);
        float sa = sinf(ang_step*ix);

        for(float r=rad_min;r<=rad_max;r++) {
            float x = r*ca + N/2;
            float y = r*sa + N/2;

            int ix0 = (int)floorf(x);
            int iy0 = (int)floorf(y);

            if (ix0 < 0 || ix0 >= n-1 || iy0 < 0 || iy0 >= n - 1)
                continue;

            float wx = x - ix0;
            float wy = y - iy0;

            float v00 = p_frame[ ix0   + n*(iy0  ) ];
            float v10 = p_frame[ ix0+1 + n*(iy0  ) ];
            float v01 = p_frame[ ix0   + n*(iy0+1) ];
            float v11 = p_frame[ ix0+1 + n*(iy0+1) ];

            float val = 0.0f;

            val += v00*(1-wx)*(1-wy);
            val += v10*(  wx)*(1-wy);
            val += v01*(1-wx)*(  wy);
            val += v11*(  wx)*(  wy);

            if(val>0) {
                num += (r*val);
                den += val;
            }
        }

        if(den < SUSAN_FLOAT_TOL)
            return rad;
        else
            return num/den;
    }

    /// Ring of the PS of the linearized spectrum: its radius is proportional to the defocus in that direction,
    /// r(theta) = m + a cos 2theta + b sin 2theta (linear least squares; no ellipse approximation). m per projection;
    /// (a,b), the objective lens astigmatism, shared by the series: weighted mean of the per-projection (a,b)
    /// (weights 1/variance, projections more than 3 sigma away dropped), set to 0 below ASTIG_SIGMA standard
    /// errors. ELLIPSE_FIT_ITERS passes, the sampling re-centred on the last curve. Writes U, V (PS px) and the angle
    /// of the largest radius (PS frame) into c_estimate.
    void fit_harmonic_series(float*p_data,int scale) {
        int n = (int)N;
        int nr = 2*int(R); /// R directions over [0,pi), 2R over [0,2pi)
        std::vector<float>  r_arr((size_t)nr);
        std::vector<double> c2a((size_t)nr), s2a((size_t)nr);
        Eigen::Matrix3d XtX = Eigen::Matrix3d::Zero();
        for(int ix=0;ix<nr;ix++) {
            double a = (double)ang_step*ix;
            c2a[ix] = cos(2*a); s2a[ix] = sin(2*a);
            Eigen::Vector3d x(1.0,c2a[ix],s2a[ix]);
            XtX += x*x.transpose();
        }
        Eigen::Matrix3d XtX_inv = XtX.inverse();
        std::vector<double> coef((size_t)(3*K)), var((size_t)K);
        std::vector<char> use((size_t)K);
        double sa = 0, sb = 0;
        for(int k=0;k<K;k++) {
            c_estimate[k].U = c_estimate[k].V = scale*c_ini_idx[k];
            c_estimate[k].angle = 0;
        }
        for(int it=0;it<ELLIPSE_FIT_ITERS;it++) {
            for(int k=0;k<K;k++) {
                float*p_frame = p_data + k*n*n;
                Eigen::Vector3d Xty = Eigen::Vector3d::Zero();
                for(int ix=0;ix<nr;ix++) {
                    r_arr[ix] = sample_peak(ix,k,p_frame);
                    Xty += Eigen::Vector3d(1.0,c2a[ix],s2a[ix])*r_arr[ix];
                }
                Eigen::Vector3d c = XtX_inv*Xty;
                /// neighbouring directions read overlapping pixels: AR(1) correction of the residual variance
                double r0 = 0, r1 = 0, e_prev = 0, e_first = 0;
                for(int ix=0;ix<nr;ix++) {
                    double e = r_arr[ix] - (c(0)+c(1)*c2a[ix]+c(2)*s2a[ix]);
                    r0 += e*e;
                    if( ix > 0 ) r1 += e*e_prev; else e_first = e;
                    e_prev = e;
                }
                r1 += e_prev*e_first;
                double rho = (r0 > 0) ? fmin(fmax(r1/r0,0.0),0.95) : 0.0;
                coef[3*k] = c(0); coef[3*k+1] = c(1); coef[3*k+2] = c(2);
                var[k] = r0/fmax(nr-3,1)*0.5*(XtX_inv(1,1)+XtX_inv(2,2))*(1+rho)/(1-rho);
            }
            if( astig_type != ASTIG_SERIES ) {
                /// 0 none, 3 per projection, 1 magnitude: one U-V per series (sum (|z|^2 - 2var)/var / sum 1/var,
                /// tested against chi^2_2 per projection), the angle of each projection where its |z| >= 2 sigma.
                double amp = 0, stat = 0;
                int n_ok = 0, n_ang = 0;
                if( astig_type == ASTIG_MAGNITUDE ) {
                    double s_z = 0, s_w = 0, s_q = 0;
                    for(int k=0;k<K;k++) {
                        if( !(var[k] > 0) || !std::isfinite(var[k]) || !(coef[3*k] > 0) ) continue;
                        double z2 = coef[3*k+1]*coef[3*k+1]+coef[3*k+2]*coef[3*k+2];
                        s_q += z2/var[k]; s_z += (z2-2*var[k])/var[k]; s_w += 1/var[k]; n_ok++;
                    }
                    stat = (n_ok > 0) ? (s_q - 2*n_ok)/(2*sqrt(double(n_ok))) : 0;
                    amp  = (s_w > 0) ? sqrt(fmax(s_z/s_w,0.0)) : 0;
                    if( stat < ASTIG_SIGMA ) amp = 0;
                }
                for(int k=0;k<K;k++) {
                    double am = 0, th = 0;
                    double z = sqrt(coef[3*k+1]*coef[3*k+1]+coef[3*k+2]*coef[3*k+2]);
                    bool ok = (var[k] > 0) && std::isfinite(var[k]) && (coef[3*k] > 0);
                    if( astig_type == ASTIG_PROJECTION && ok ) { am = z; th = 0.5*atan2(coef[3*k+2],coef[3*k+1]); }
                    if( astig_type == ASTIG_MAGNITUDE && ok && z >= 2*sqrt(var[k]) ) { am = amp; th = 0.5*atan2(coef[3*k+2],coef[3*k+1]); if( am > 0 ) n_ang++; }
                    c_estimate[k].U = coef[3*k] + am;
                    c_estimate[k].V = coef[3*k] - am;
                    c_estimate[k].angle = th;
                }
                astig_amp_px = amp; astig_sigma = stat; astig_theta = 0; astig_n = (astig_type == ASTIG_MAGNITUDE) ? n_ang : 0;
                continue;
            }
            /// series astigmatism
            for(int k=0;k<K;k++) use[k] = (var[k] > 0) && std::isfinite(var[k]) && (coef[3*k] > 0);
            double sw = 0;
            for(int rep=0;rep<3;rep++) {
                sw = 0; sa = 0; sb = 0;
                for(int k=0;k<K;k++) if( use[k] ) { sw += 1/var[k]; sa += coef[3*k+1]/var[k]; sb += coef[3*k+2]/var[k]; }
                if( sw <= 0 ) break;
                sa /= sw; sb /= sw;
                for(int k=0;k<K;k++) {
                    if( !use[k] ) continue;
                    double da = coef[3*k+1]-sa, db = coef[3*k+2]-sb;
                    if( sqrt((da*da+db*db)/var[k]) > 3 ) use[k] = false;
                }
            }
            double se  = (sw > 0) ? 1/sqrt(sw) : 0;
            double amp = sqrt(sa*sa+sb*sb);
            astig_amp_px = amp; astig_sigma = (se > 0) ? amp/se : 0; astig_theta = 0.5*atan2(sb,sa);
            astig_n = 0;
            for(int k=0;k<K;k++) if( use[k] ) astig_n++;
            if( astig_sigma < ASTIG_SIGMA ) { sa = 0; sb = 0; }
            double am = sqrt(sa*sa+sb*sb), th = 0.5*atan2(sb,sa);
            for(int k=0;k<K;k++) {
                c_estimate[k].U = coef[3*k] + am;
                c_estimate[k].V = coef[3*k] - am;
                c_estimate[k].angle = th;
            }
        }
    }

    void fit_ellipsoid(float*p_data,const char*out_dir,bool is_overfocus,int scale=2) {

        int n = (int)N;
        fit_harmonic_series(p_data,scale);

        if( log_level > 0 ) {
            sprintf(filename,"%s/ctf_ellipse_fit",out_dir);
            IO::create_dir(filename);
            float vmin=0;
            float vmax=0;
            float vavg=0;
            float vstd=0;
            Math::get_min_max_avg_std(vmin,vmax,vavg,vstd,p_data,(int)(N*N*K));
            float min_val = fmaxf( vmin, vavg - 10*vstd );
            float max_val = fminf( vmax, vavg + 25*vstd );
            for(int k=0;k<K;k++) {
                float*p_frame = p_data + k*n*n;
                sprintf(filename,"%s/ctf_ellipse_fit/projection_%02d.svg",out_dir,k);
                ctf_ellipse_fit_to_svg(filename,p_frame,(int)N,min_val,max_val,lin_fpix_to_defocus/scale,
                                       c_estimate[k].U,c_estimate[k].V,c_estimate[k].angle,
                                       def_max_angs*SVG_DEF_MARGIN);
            }
        }

        /// To Angstroms
        float def_sign = is_overfocus ? -1.0f : 1.0f;
        for(int k=0;k<K;k++) {
            c_estimate[k].U *= def_sign*lin_fpix_to_defocus/scale;
            c_estimate[k].V *= def_sign*lin_fpix_to_defocus/scale;
            /// The ellipse angle is that of the major axis in the PS frame (x column, y row); calc_def
            /// (create_ctf) puts the largest defocus U at -angle. Written in (-90,90].
            float a = -c_estimate[k].angle*RAD2DEG;
            c_estimate[k].angle = 90.0f - fmodf(fmodf(90.0f - a,180.0f) + 180.0f,180.0f);
        }

    }

    void save_fitting(const char*out_dir,float*c_buffer,GPU::GArrSingle&hermitian_input) {
        GPU::GArrSingle  g_vis;
        GPU::GArrDefocus g_def;
        g_def.alloc(K);
        g_vis.alloc(N*N*K);
        g_vis.clear();

        cudaMemcpy((void*)g_def.ptr, (const void*)c_estimate, sizeof(Defocus)*int(K),cudaMemcpyHostToDevice);

        dim3 blk = GPU::get_block_size_2D();

        int3 siz_hermitian = make_int3(M,N,K);
        dim3 grd_hermitian = GPU::calc_grid_size(blk,siz_hermitian);

        int3 siz_full = make_int3(N,N,K);
        dim3 grd_full = GPU::calc_grid_size(blk,siz_full);

        GpuKernelsCtf::vis_copy_data<<<grd_hermitian,blk>>>(g_vis.ptr,hermitian_input.ptr,1.0f/6,0.5f,siz_full,siz_hermitian);
        GpuKernelsCtf::vis_add_ctf<<<grd_full,blk>>>(g_vis.ptr,g_def.ptr,apix,lambda_pi,lambda3_Cs_pi_2,AC,siz_full);

        save_gpu_mrc(c_buffer,g_vis.ptr,N,N,K,out_dir,"ctf_fitting.mrc",0);
    }

    void save_defocus_result(const char*out_dir) {
        sprintf(filename,"%s/defocus.txt",out_dir);
        FILE*fp = fopen(filename,"w");
        for(int k=0;k<K;k++) {
            IO::DefocusIO::write(fp,c_estimate[k],c_prj_wgt[k]);
        }

        fclose(fp);
    }




};

#endif /// CTF_LINEARIZER_H

