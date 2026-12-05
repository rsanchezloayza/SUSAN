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

#ifndef CTF_REFINER_H
#define CTF_REFINER_H

#include <iostream>
#include "datatypes.h"
#include "thread_sharing.h"
#include "thread_base.h"
#include "pool_coordinator.h"
#include "particles.h"
#include "tomogram.h"
#include "reference.h"
#include "ref_maps.h"
#include "stack_reader.h"
#include "gpu.h"
#include "gpu_kernel.h"
#include "gpu_rand.h"
#include "gpu_kernel_ctf.h"
#include "substack_crop.h"
#include "mrc.h"
#include "io.h"
#include "ref_ali.h"
#include "ctf_refiner_args.h"
#include "ctf_stats.h"
#include "ali_stats.h"
#include "peak_stats.h"
#include "cc_tracker.h"
#include "progress.h"

typedef enum {
    CTF_REF=1
} CtfRefCmd;

class CtfRefBuffer {

public:
    GPU::GHostSingle  c_stk;
    GPU::GHostFloat2  c_pad;
    GPU::GHostProj2D  c_ali;
    GPU::GHostDefocus c_def;
    GPU::GArrSingle   g_stk;
    GPU::GArrSingle2  g_pad;
    GPU::GArrProj2D   g_ali;
    GPU::GArrDefocus  g_def;
    Particle ptcl;
    CtfConst ctf_vals;
    int      K;
    int      r_ix;
    int      class_ix;
    int      ptcl_gix;   /// global particle index (rows of CtfStats)

    CtfRefBuffer(int N,int max_k) {
        c_stk.alloc(N*N*max_k);
        g_stk.alloc(N*N*max_k);
        c_pad.alloc(max_k);
        g_pad.alloc(max_k);
        c_ali.alloc(max_k);
        g_ali.alloc(max_k);
        c_def.alloc(max_k);
        g_def.alloc(max_k);
        K = 0;
        r_ix     = 0;
        class_ix = 0;
    }

    ~CtfRefBuffer() {
    }

};

class CtfRefGpuWorker : public Worker {

protected:
    class Refine{
    public:
        int M;
        int N;
        int max_K;

        GPU::GArrSingle2 prj_buf;
        GPU::GArrSingle  ctf_ite;

        Refine(int m, int n, int k) {
            M = m;
            N = n;
            max_K = k;
            prj_buf.alloc(m*n*k);
            ctf_ite.alloc(m*n*k);
        }

        ~Refine() {
        }

        void load_buf(GPU::GArrSingle2&data_in,int k,GPU::Stream&stream) {
            GPU::copy_async(prj_buf.ptr,data_in.ptr,M*N*k,stream.strm);
        }

        void apply_ctf(GPU::GArrSingle2&data_out,DefocusDelta delta,CtfRefBuffer*ptr,bool use_phase_flip,GPU::Stream&stream) {
            bool use_bfactor = false;
            int3 ss = make_int3(M,N,ptr->K);
            dim3 blk = GPU::get_block_size_2D();
            dim3 grd = GPU::calc_grid_size(blk,M,N,ptr->K);
            GpuKernelsCtf::create_ctf<<<grd,blk,0,stream.strm>>>(ctf_ite.ptr,delta,ptr->ctf_vals,ptr->g_def.ptr,use_bfactor,use_phase_flip,ss);
            GpuKernels::multiply<<<grd,blk,0,stream.strm>>>(data_out.ptr,prj_buf.ptr,ctf_ite.ptr,ss);
        }
    };

public:
    int gpu_ix;
    int N;
    int M;
    int P;
    int R;
    int pad_type;
    int max_K;
    float def_range;
    float def_step;
    float ang_range;
    float ang_step;
    float ph_shft_range;
    float ph_shft_step;
    float grid_def_step;
    float grid_ang_step;
    float grid_ph_step;
    int   grid_def_n;
    int   grid_ang_n;
    int   grid_ph_n;
    float offset_sigma;   // pixels; Gaussian σ on translation magnitude. 0 ⇒ disabled.
    float defocus_sigma;  // Å;      Gaussian σ on |(dU,dV)|.            0 ⇒ disabled.
    float phase_sigma;    // rad;    Gaussian σ on phase-shift magnitude. 0 ⇒ disabled.
    int   cc_type;
    bool  use_halves;
    bool  astigmatism;
    bool  phase_flip;
    float3 bandpass;
    float2 ssnr; /// x=F; y=S;
    float4 off_par;

    std::vector<float> noise_tmp;
    bool               use_prior;

    DoubleBufferHandler *p_buffer;
    RefMap              *p_refs;
    CtfStats            *p_stats;   /// CTF statistics (output_type refinement_stats), NULL when disabled
    AliStats            *p_covar;   /// evidence at the solution (output_type refinement_covar), NULL when disabled

    CtfRefGpuWorker() {
        p_stats = NULL;
        p_covar = NULL;
    }

    ~CtfRefGpuWorker() {
    }

protected:
    int NP;
    int MP;

    GPU::GArrSingle  stats_prof;
    GPU::GArrSingle  stats_curv;
    GPU::GArrSingle  stats_dref;
    GPU::GHostSingle hstats_prof;
    GPU::GHostSingle hstats_curv;
    GPU::GHostSingle hstats_dref;

    std::vector<float>   st_row;          /// refinement_covar: raw CC row of a projection
    PeakStats::Workspace st_ws;
    std::vector<float>   cov_c0, cov_cs;  /// refinement_covar: best raw CC at the solution and at +-step

    void main() {

        NP = N+P;
        MP = (NP/2)+1;

        /// The ranges are total widths, as in the aligner's angular search: the grids cover -range/2 .. range/2.
        grid_def_n = ArgsCtfRef::grid_points(grid_def_step,def_range    ,def_step    );
        grid_ang_n = ArgsCtfRef::grid_points(grid_ang_step,ang_range    ,ang_step    );
        grid_ph_n  = ArgsCtfRef::grid_points(grid_ph_step ,ph_shft_range,ph_shft_step);

        GPU::set_device(gpu_ix);

        /// Lookup table for the Kaiser-Bessel extraction kernel; per-device, so
        /// it has to follow set_device and precede any extract_stk_kb launch.
        GpuKernelsVol::init_kb_lut();

        int current_cmd;
        GPU::Stream stream;
        stream.configure();

        AliSubstack ss_data(M,N,max_K,P,stream);

        uint32 off_type = CIRCLE;

        AliData ali_data(MP,NP,max_K,off_par,off_type,stream);

        /// Priors scaled per projection by the CC noise on a ring outside the peak (prior_lambda, cc_tracker.h).
        use_prior = (p_stats == NULL) && (offset_sigma > 0 || defocus_sigma > 0 || phase_sigma > 0);
        if( use_prior || p_covar != NULL ) {
            ali_data.set_noise_ring(2,bandpass.y);
            if( ali_data.n_noise == 0 ) {
                if( worker_id == 0 )
                    fprintf(stderr,"Warning: no room for the noise ring of the priors / covariance in box %d; "
                                   "priors disabled, lambda NaN.\n",NP);
                use_prior = false;
            }
            noise_tmp.resize(ali_data.n_noise);
        }
        if( p_covar != NULL ) {
            st_row.resize(ali_data.n_pts);
            cov_c0.resize(max_K);
            cov_cs.resize(2*max_K);
        }

        RadialAverager rad_avgr(MP,NP,max_K);

        Refine ctf_ref(MP,NP,max_K);

        if( p_stats != NULL ) {
            stats_prof.alloc((size_t)CtfStats::NPQ*max_K*p_stats->NB);
            stats_curv.alloc((size_t)2*p_stats->ND);
            stats_dref.alloc(2*max_K);
            hstats_prof.alloc((size_t)CtfStats::NPQ*max_K*p_stats->NB);
            hstats_curv.alloc((size_t)2*p_stats->ND);
            hstats_dref.alloc(2*max_K);
        }

        int num_vols = R;
        if( use_halves ) num_vols = 2*R;
        AliRef*vols = new AliRef[num_vols];
        allocate_references(vols,rad_avgr);

        GPU::sync();

        while( (current_cmd = worker_cmd->read_command()) >= 0 ) {
            switch(current_cmd) {
                case CTF_REF:
                    refine_ctf(vols,ctf_ref,ss_data,ali_data,rad_avgr,stream);
                    break;
                default:
                    break;
            }
        }

        GPU::sync();
        delete [] vols;
    }

    void allocate_references(AliRef*vols,RadialAverager&rad_avgr) {
        GPU::GArrSingle  g_raw;
        GPU::GArrSingle  g_pad;
        GPU::GArrSingle2 g_fou;

        g_raw.alloc(N*N*N);
        g_pad.alloc(NP*NP*NP);
        g_fou.alloc(MP*NP*NP);

        GpuFFT::FFT3D fft3;
        fft3.alloc(NP);

        if( use_halves ) {
            for(int r=0;r<R;r++) {
                upload_ref(g_pad,g_raw,p_refs[r].half_A);
                exec_fft3(g_fou,g_pad,fft3);
                vols[2*r  ].allocate(g_fou,MP,NP);

                upload_ref(g_pad,g_raw,p_refs[r].half_B);
                exec_fft3(g_fou,g_pad,fft3);
                vols[2*r+1].allocate(g_fou,MP,NP);
            }
        }
        else {
            for(int r=0;r<R;r++) {
                upload_ref(g_pad,g_raw,p_refs[r].map);
                exec_fft3(g_fou,g_pad,fft3);
                vols[r].allocate(g_fou,MP,NP);
            }
        }
    }

    void upload_ref(GPU::GArrSingle&g_pad,GPU::GArrSingle&g_raw,single*data) {
        cudaError_t err = cudaMemcpy((void*)g_raw.ptr,(const void*)data,sizeof(single)*N*N*N,cudaMemcpyHostToDevice);
        if( err != cudaSuccess ) {
            fprintf(stderr,"Error uploading volume to CUDA memory. ");
            fprintf(stderr,"GPU error: %s.\n",cudaGetErrorString(err));
            exit(1);
        }
        g_pad.clear();

        int3 pad = make_int3(P/2,P/2,P/2);
        int3 ss_raw = make_int3(N,N,N);
        int3 ss_pad = make_int3(NP,NP,NP);

        dim3 blk = GPU::get_block_size_2D();
        dim3 grd = GPU::calc_grid_size(blk,N,N,N);
	dim3 grdP = GPU::calc_grid_size(blk,NP,NP,NP);
        
        GpuKernels::load_pad<<<grd,blk>>>(g_pad.ptr,g_raw.ptr,pad,ss_raw,ss_pad);
        GpuKernelsVol::grid_correct_kb_fwd<<<grdP,blk>>>(g_pad.ptr,NP);
    }

    void exec_fft3(GPU::GArrSingle2&g_fou,GPU::GArrSingle&g_pad,GpuFFT::FFT3D&fft3) {
        dim3 blk = GPU::get_block_size_2D();
        dim3 grdR = GPU::calc_grid_size(blk,NP,NP,NP);
        dim3 grdC = GPU::calc_grid_size(blk,MP,NP,NP);
        int3 ss   = make_int3(MP,NP,NP);
        GpuKernels::fftshift3D<<<grdR,blk>>>(g_pad.ptr,NP);
        fft3.exec(g_fou.ptr,g_pad.ptr);
        GpuKernels::sampling_correction_3D<<<grdC,blk>>>(g_fou.ptr,2.0,MP,NP);
        GpuKernels::fftshift3D<<<grdC,blk>>>(g_fou.ptr,MP,NP);
        GpuKernels::divide<<<grdC,blk>>>(g_fou.ptr,NP*NP*NP,ss);
    }

    void refine_ctf(AliRef*vols,Refine&ctf_ref,AliSubstack&ss_data,AliData&ali_data,RadialAverager&rad_avgr,GPU::Stream&stream) {
        p_buffer->RO_sync();
        while( p_buffer->RO_get_status() > DONE ) {
            if( p_buffer->RO_get_status() == READY ) {
                CtfRefBuffer*ptr = (CtfRefBuffer*)p_buffer->RO_get_buffer();
                add_data(ss_data,ptr,rad_avgr,stream);
                if( p_stats != NULL )
                    stats_particle(vols[ptr->r_ix],ss_data,ptr,ali_data,stream);
                else
                    search_ctf(vols[ptr->r_ix],ss_data,ctf_ref,ptr,ali_data,rad_avgr,stream);
                stream.sync();
            }
            p_buffer->RO_sync();
        }
    }

    void add_data(AliSubstack&ss_data,CtfRefBuffer*ptr,RadialAverager&rad_avgr,GPU::Stream&stream) {

        /// Steps:
        /// - [optional] Pad the substack [gaussian or zero padding].
        /// - Add the data to the substack.
        /// - [optional] Apply spectral weighting CFSC+SSNR.
        /// - Apply dose weighting/exposure filtering.
        /// - Normalize substacks energy (per projection).
        /// - Apply bandpass.

        if( pad_type == PAD_ZERO     ) ss_data.pad_zero  (stream);
        if( pad_type == PAD_GAUSSIAN ) ss_data.pad_normal(ptr->g_pad,ptr->K,stream);

        ss_data.add_data(ptr->g_stk,ptr->g_ali,ptr->K,stream);

        if( cc_type_whitens_substack(cc_type) ) {
            rad_avgr.calculate_FRC(ss_data.ss_fourier,ptr->K,stream);
            rad_avgr.apply_FRC(ss_data.ss_fourier,ptr->ctf_vals,ssnr,ptr->K,stream);
        }

        ss_data .apply_exposure_filt(ptr->ctf_vals,ptr->g_def,ptr->K,stream);
        rad_avgr.normalize_stacks(ss_data.ss_fourier,ptr->K,stream);
        ss_data .apply_bandpass(ptr->g_def,bandpass,ptr->K,stream);
    }

    void debug_fourier_stack(const char*filename,GPU::GArrSingle2&g_fou,GPU::Stream&stream) {
        GPU::GArrSingle2 g_work;
        g_work.alloc( NP*NP*max_K );
        GPU::copy_async(g_work.ptr,g_fou.ptr,MP*NP*max_K,stream.strm);

        GpuFFT::IFFT2D ifft2;
        ifft2.alloc(MP,NP,max_K);
        ifft2.set_stream(stream.strm);

        GPU::GArrSingle g_real;
        g_real.alloc( NP*NP*max_K );

        GPU::GHostSingle buffer;
        buffer.alloc(NP*NP*max_K);

        int3 ss_fou = make_int3(MP,NP,max_K);
        int3 ss_pad = make_int3(NP,NP,max_K);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd_f = GPU::calc_grid_size(blk,MP,NP,max_K);
        dim3 grd_r = GPU::calc_grid_size(blk,NP,NP,max_K);

        GpuKernels::fftshift2D<<<grd_f,blk,0,stream.strm>>>(g_work.ptr,ss_fou);
        GpuKernels::sampling_correction_2D<<<grd_f,blk,0,stream.strm>>>(g_work.ptr,0.5,ss_fou);
        ifft2.exec(g_real.ptr,g_work.ptr);
        GpuKernels::fftshift2D<<<grd_r,blk,0,stream.strm>>>(g_real.ptr,ss_pad);
        GPU::download_async(buffer.ptr,g_real.ptr,NP*NP*max_K,stream.strm);
        stream.sync();

        Mrc::write(buffer.ptr,NP,NP,max_K,filename);
    }

    void search_ctf(AliRef&vol,AliSubstack&ss_data,Refine&ctf_ref,CtfRefBuffer*ptr,AliData&ali_data,RadialAverager&rad_avgr,GPU::Stream&stream) {

        Rot33 Rot;
        
        // Per-projection joint-MAP tracker over (translation, dU, dV, dA, dP): three independent Gaussian priors
        // (offset / defocus / phase) added in log-likelihood units (cc_tracker.h); disabled when sigma <= 0.
        CcTrackerDefocusArrMax cc_tracker_arr(ptr->K,
                                              ali_data.c_pts, ali_data.n_pts,
                                              offset_sigma, defocus_sigma, phase_sigma);

        // Apply 3D alignment
        M33f  R_ali;
        Math::eZYZ_Rmat(R_ali,ptr->ptcl.ali_eu[ptr->class_ix]);
        Math::set(Rot,R_ali.transpose());
        ali_data.pre_rotate_reference(Rot,ptr->g_ali,ptr->K,stream);

        // No additional 3D rotation per projection
        M33f  R_eye = Eigen::MatrixXf::Identity(3,3);
        Math::set(Rot,R_eye);

        /// Steps:
        /// - Calculate new rotation matrices.
        /// - Project the reference.
        /// - Apply FRC-based spectral weighting and bandpass.
        ali_data.rotate_projections(Rot,ptr->g_ali,ptr->K,stream);
        ali_data.project(vol.ref,ptr->g_def,bandpass,ptr->K,stream);

        ctf_ref.load_buf(ali_data.prj_c,ptr->K,stream); /// Fixed copy of projections

        DefocusDelta delta_w = {0.f,0.f,0.f,0.f};

        /// Prior scale per projection, at the metadata CTF (delta 0).
        if( use_prior ) {
            ctf_ref.apply_ctf(ali_data.prj_c,delta_w,ptr,phase_flip,stream);
            rad_avgr.normalize_stacks(ali_data.prj_c,ptr->K,stream);
            ali_data.multiply(ss_data.ss_fourier,ptr->K,stream);
            ali_data.kb_prefilter(ptr->K,stream);
            ali_data.invert_fourier(ptr->K,stream);
            ali_data.download_cc(ptr->g_ali,ptr->K,stream);
            ali_data.download_noise_cc(ptr->g_ali,ptr->K,stream);
            stream.sync();
            for(int i=0;i<ptr->K;i++) {
                memcpy(noise_tmp.data(),ali_data.c_noise_cc+i*ali_data.n_noise,sizeof(float)*ali_data.n_noise);
                cc_tracker_arr.set_lambda(i,prior_lambda(noise_tmp.data(),ali_data.n_noise,ali_data.c_cc+i*ali_data.n_pts,ali_data.n_pts));
            }
        }

        if( astigmatism ) {
            for( int iU=-grid_def_n; iU<=grid_def_n; iU++ ) {
                delta_w.U  = ((float)iU)*grid_def_step;
                for( int iV=-grid_def_n; iV<=grid_def_n; iV++ ) {
                    delta_w.V  = ((float)iV)*grid_def_step;
                    for( int iA=-grid_ang_n; iA<=grid_ang_n; iA++ ) {
                        delta_w.angle_deg  = ((float)iA)*grid_ang_step;
                        for( int iP=-grid_ph_n; iP<=grid_ph_n; iP++ ) {
                            delta_w.phase_shift_rad = ((float)iP)*grid_ph_step;
                            /// - Apply CTF.
                            /// - Normalize reference projections.
                            ctf_ref.apply_ctf(ali_data.prj_c,delta_w,ptr,phase_flip,stream);
                            rad_avgr.normalize_stacks(ali_data.prj_c,ptr->K,stream);

                            /// - Multiply in fourier space.
                            /// - Invert to real space.
                            ali_data.multiply(ss_data.ss_fourier,ptr->K,stream);
                            ali_data.kb_prefilter(ptr->K,stream);
                            ali_data.invert_fourier(ptr->K,stream);
                            
                            ali_data.download_cc(ptr->g_ali,ptr->K,stream);
                            stream.sync();

                            cc_tracker_arr.push(ali_data.c_cc, ali_data.n_pts, delta_w);
                        }
                    }
                }
            }
        }
        else {
            for( int iU=-grid_def_n; iU<=grid_def_n; iU++ ) {
                delta_w.U = ((float)iU)*grid_def_step;
                delta_w.V = delta_w.U;
                delta_w.angle_deg  = 0.0f;

                for( int iP=-grid_ph_n; iP<=grid_ph_n; iP++ ) {
                    delta_w.phase_shift_rad = ((float)iP)*grid_ph_step;
                    /// - Apply CTF.
                    /// - Normalize reference projections.

                    ctf_ref.apply_ctf(ali_data.prj_c,delta_w,ptr,phase_flip,stream);
                    rad_avgr.normalize_stacks(ali_data.prj_c,ptr->K,stream);

                    /// - Multiply in fourier space.
                    /// - Invert to real space.
                    ali_data.multiply(ss_data.ss_fourier,ptr->K,stream);
                    ali_data.kb_prefilter(ptr->K,stream);
                    ali_data.invert_fourier(ptr->K,stream);

                    ali_data.download_cc(ptr->g_ali,ptr->K,stream);
                    stream.sync();

                    cc_tracker_arr.push(ali_data.c_cc, ali_data.n_pts, delta_w);
                }
            }
        }

        single cc_acc=0,wgt_acc=0,cc_cur=0;
        for(int i=0;i<ptr->K;i++) {
            if( ptr->c_ali.ptr[i].w > 0 ) {
                cc_cur   = cc_tracker_arr.get_cc(i);
                cc_acc  += cc_cur;
                wgt_acc += ptr->ptcl.prj_w[i];

                DefocusDelta best_def = cc_tracker_arr.get_def(i);
                Defocus      def_rslt = {};
                def_rslt.U       = best_def.U;
                def_rslt.V       = best_def.V;
                def_rslt.angle   = best_def.angle_deg;
                def_rslt.ph_shft = best_def.phase_shift_rad;
                
                update_particle_projection(ptr->ptcl,
                                   def_rslt, cc_tracker_arr.get_vec(i), cc_cur,
                                   i, ptr->ctf_vals.apix);
            }
        }
        
        ptr->ptcl.ali_cc[ptr->class_ix] = cc_acc/fmax(wgt_acc,1.0);

        if( p_covar != NULL )
            covar_ctf(ss_data,ctf_ref,ptr,ali_data,rad_avgr,cc_tracker_arr,stream);
    }

    /// CC maps (k rows, weighted by the projection weight) of the CTF of ptr->g_def plus delta, downloaded to c_cc.
    void correlate_ctf(const DefocusDelta&delta,AliSubstack&ss_data,Refine&ctf_ref,CtfRefBuffer*ptr,AliData&ali_data,RadialAverager&rad_avgr,GPU::Stream&stream) {
        ctf_ref.apply_ctf(ali_data.prj_c,delta,ptr,phase_flip,stream);
        rad_avgr.normalize_stacks(ali_data.prj_c,ptr->K,stream);
        ali_data.multiply(ss_data.ss_fourier,ptr->K,stream);
        ali_data.kb_prefilter(ptr->K,stream);
        ali_data.invert_fourier(ptr->K,stream);
        ali_data.download_cc(ptr->g_ali,ptr->K,stream);
    }

    /// output_type refinement_covar: the evidence at the refined CTF, per projection: the raw CC map (not weighted by
    /// prj_w, no priors) over the offsets (PeakStats fields), lambda of its noise ring (cc_tracker.h) and the
    /// curvature of the best raw CC over the offsets along each searched axis by finite differences at +- its grid
    /// step (ali_stats.h, AliCovar::FIELDS_CTF). The particle is already updated; g_def is moved to the solution.
    void covar_ctf(AliSubstack&ss_data,Refine&ctf_ref,CtfRefBuffer*ptr,AliData&ali_data,RadialAverager&rad_avgr,CcTrackerDefocusArrMax&trk,GPU::Stream&stream) {
        const int n_pts = ali_data.n_pts;
        const int n_noise = ali_data.n_noise;
        for(int i=0;i<ptr->K;i++) {
            if( ptr->c_ali.ptr[i].w <= 0 ) continue;
            DefocusDelta b = trk.get_def(i);
            ptr->c_def.ptr[i].U       += b.U;
            ptr->c_def.ptr[i].V       += b.V;
            ptr->c_def.ptr[i].angle   += b.angle_deg;
            ptr->c_def.ptr[i].ph_shft += b.phase_shift_rad;
        }
        GPU::upload_async(ptr->g_def.ptr,ptr->c_def.ptr,ptr->K,stream.strm);

        DefocusDelta delta = {0.f,0.f,0.f,0.f};
        correlate_ctf(delta,ss_data,ctf_ref,ptr,ali_data,rad_avgr,stream);
        if( n_noise > 0 )
            ali_data.download_noise_cc(ptr->g_ali,ptr->K,stream);
        stream.sync();
        for(int i=0;i<ptr->K;i++) {
            cov_c0[i] = NAN;
            const float w = ptr->c_ali.ptr[i].w;
            if( w <= 0 ) continue;
            const float*c = ali_data.c_cc + (size_t)i*n_pts;
            float m = -INFINITY;
            for(int j=0;j<n_pts;j++) {
                st_row[j] = c[j]/w;
                if( std::isfinite(st_row[j]) ) m = std::max(m,st_row[j]);
            }
            PeakStats::compute(st_ws,p_covar->particle_row(ptr->ptcl_gix,i),st_row.data(),n_pts,
                               p_covar->pts_x.data(),p_covar->pts_y.data(),p_covar->step,p_covar->excl);
            cov_c0[i] = m;
            if( n_noise > 0 ) {
                for(int j=0;j<n_noise;j++) noise_tmp[j] = ali_data.c_noise_cc[(size_t)i*n_noise+j]/w;
                p_covar->covar_row(ptr->ptcl_gix,i)[0] = prior_lambda(noise_tmp.data(),n_noise,st_row.data(),n_pts);
            }
        }

        for(int ax=0;ax<4;ax++) {
            const float d = p_covar->cov_step[ax];
            if( !(d > 0) ) continue;
            for(int sg=0;sg<2;sg++) {
                const float h = sg ? -d : d;
                delta.U = delta.V = delta.angle_deg = delta.phase_shift_rad = 0.f;
                if( ax == 0 ) { delta.U = h; delta.V =  h; }
                if( ax == 1 ) { delta.U = h; delta.V = -h; }
                if( ax == 2 ) delta.angle_deg = h;
                if( ax == 3 ) delta.phase_shift_rad = h*float(M_PI)/180.f;
                correlate_ctf(delta,ss_data,ctf_ref,ptr,ali_data,rad_avgr,stream);
                stream.sync();
                for(int i=0;i<ptr->K;i++) {
                    const float w = ptr->c_ali.ptr[i].w;
                    if( w <= 0 ) continue;
                    const float*c = ali_data.c_cc + (size_t)i*n_pts;
                    float m = -INFINITY;
                    for(int j=0;j<n_pts;j++)
                        if( std::isfinite(c[j]) ) m = std::max(m,c[j]/w);
                    cov_cs[2*i+sg] = m;
                }
            }
            for(int i=0;i<ptr->K;i++) {
                if( ptr->c_ali.ptr[i].w <= 0 ) continue;
                p_covar->covar_row(ptr->ptcl_gix,i)[1+ax] = (cov_cs[2*i]+cov_cs[2*i+1]-2*cov_c0[i])/(d*d);
            }
        }
    }

    /// output_type refinement_stats: the particle's profiles over the linearized coordinate and its depth curves, added to
    /// the worker's partial sums of the CtfStats (the particle is not modified)
    void stats_particle(AliRef&vol,AliSubstack&ss_data,CtfRefBuffer*ptr,AliData&ali_data,GPU::Stream&stream) {
        Rot33 Rot;
        M33f  R_ali;
        Math::eZYZ_Rmat(R_ali,ptr->ptcl.ali_eu[ptr->class_ix]);
        Math::set(Rot,R_ali.transpose());
        ali_data.pre_rotate_reference(Rot,ptr->g_ali,ptr->K,stream);
        M33f  R_eye = Eigen::MatrixXf::Identity(3,3);
        Math::set(Rot,R_eye);
        ali_data.rotate_projections(Rot,ptr->g_ali,ptr->K,stream);
        ali_data.project(vol.ref,ptr->g_def,bandpass,ptr->K,stream);

        int K = ptr->K, NB = p_stats->NB, ND = p_stats->ND;
        memcpy(hstats_dref.ptr,p_stats->dref_tomo(ptr->ptcl_gix),sizeof(float)*K);
        memcpy(hstats_dref.ptr+K,p_stats->r22_tomo(ptr->ptcl_gix),sizeof(float)*K);
        GPU::upload_async(stats_dref.ptr,hstats_dref.ptr,2*K,stream.strm);
        stats_prof.clear(stream.strm);

        int3 ss = make_int3(MP,NP,K);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd = GPU::calc_grid_size(blk,MP,NP,K);
        GpuKernelsCtfStats::profile<<<grd,blk,0,stream.strm>>>(stats_prof.ptr,ss_data.ss_fourier.ptr,ali_data.prj_c.ptr,ptr->g_ali.ptr,
                                   ptr->g_def.ptr,stats_dref.ptr,ptr->ctf_vals,p_stats->vmax,NB,bandpass.x,bandpass.y,ss);
        dim3 grd_c = GPU::calc_grid_size(blk,ND,2,1);
        GpuKernelsCtfStats::depth<<<grd_c,blk,0,stream.strm>>>(stats_curv.ptr,stats_prof.ptr,stats_dref.ptr,stats_dref.ptr+K,
                                   ptr->ctf_vals,p_stats->vmax,NB,p_stats->d0,p_stats->dstep,ND,K);
        GPU::download_async(hstats_prof.ptr,stats_prof.ptr,(size_t)CtfStats::NPQ*K*NB,stream.strm);
        GPU::download_async(hstats_curv.ptr,stats_curv.ptr,(size_t)2*ND,stream.strm);
        stream.sync();

        p_stats->add_particle(worker_id,ptr->ptcl_gix,K,hstats_prof.ptr);
        memcpy(p_stats->depth_row(ptr->ptcl_gix),hstats_curv.ptr,sizeof(float)*2*ND);
    }

    void update_particle_projection(Particle&ptcl,const Defocus&delta_def,const Vec3&t,const single cc, const int prj_ix,const float apix) {
        if( ptcl.prj_w[prj_ix] > 0 ) {
            ptcl.prj_cc[prj_ix]       = cc;
            ptcl.prj_t[prj_ix].x     += t.x*apix;
            ptcl.prj_t[prj_ix].y     += t.y*apix;
            ptcl.def[prj_ix].score    = cc;
            ptcl.def[prj_ix].U       += delta_def.U;
            ptcl.def[prj_ix].V       += delta_def.V;
            ptcl.def[prj_ix].angle   += delta_def.angle;
            ptcl.def[prj_ix].ph_shft += delta_def.ph_shft;
        }
    }

};

class CtfRefRdrWorker : public Worker {

public:
    ArgsCtfRef::Info *p_info;
    float            *p_stack;
    ParticlesSubset  *p_ptcls;
    Tomogram         *p_tomo;
    RefMap           *p_refs;
    CtfStats         *p_stats;     /// NULL when disabled
    AliStats         *p_covar;     /// NULL when disabled
    int              ptcl_offset;  /// global index of the first particle of the current tomogram
    int gpu_ix;
    int max_K;
    int N;
    int M;
    int R;
    int P;
    int pad_type;
    int NP;
    int MP;

    float bp_pad;

    SubstackCrop    ss_cropper;

    CtfRefRdrWorker() {
        p_stats     = NULL;
        p_covar     = NULL;
        ptcl_offset = 0;
    }

    ~CtfRefRdrWorker() {
    }

    void setup_global_data(int id,RefMap*in_p_refs,int in_R,int in_max_K,ArgsCtfRef::Info*info,WorkerCommand*in_worker_cmd) {
        worker_id  = id;
        worker_cmd = in_worker_cmd;

        p_info   = info;
        int threads_per_gpu = (info->n_threads) / (info->n_gpu);
        gpu_ix   = info->p_gpu[ id / threads_per_gpu ];
        max_K    = in_max_K;
        pad_type = info->pad_type;

        N = info->box_size;
        M = (N/2)+1;
        P = info->pad_size;

        NP = N + P;
        MP = (NP/2)+1;

        p_refs = in_p_refs;
        R = in_R;

        ss_cropper.init(N,info->norm_type,pad_type,info->lcn_ratio);
    }

    void setup_working_data(float*stack,const ProjStats*proj_stats,ParticlesSubset*ptcls,Tomogram*tomo) {
        p_stack = stack;
        p_ptcls = ptcls;
        p_tomo  = tomo;
        ss_cropper.setup(tomo,proj_stats);
        work_progress=0;
    }

protected:
    void main() {

        GPU::set_device(gpu_ix);
        GPU::Stream stream;
        stream.configure();
        work_accumul = 0;
        CtfRefBuffer buffer_a(N,max_K);
        CtfRefBuffer buffer_b(N,max_K);
        PBarrier local_barrier(2);
        DoubleBufferHandler stack_buffer((void*)&buffer_a,(void*)&buffer_b,&local_barrier);

        CtfRefGpuWorker gpu_worker;
        init_processing_worker(gpu_worker,&stack_buffer);

        int current_cmd;

        while( (current_cmd = worker_cmd->read_command()) >= 0 ) {
            switch(current_cmd) {
                case CTF_REF:
                    crop_loop(stack_buffer,stream);
                    break;
                default:
                    break;
            }
        }
        gpu_worker.wait();
    }

    void init_processing_worker(CtfRefGpuWorker&gpu_worker,DoubleBufferHandler*stack_buffer) {
        float bp_scale = ((float)NP)/((float)N);
        bp_pad = bp_scale*p_info->fpix_roll/2;
        gpu_worker.worker_id   = worker_id;
        gpu_worker.worker_cmd  = worker_cmd;
        gpu_worker.gpu_ix      = gpu_ix;
        gpu_worker.p_buffer    = stack_buffer;
        gpu_worker.N           = N;
        gpu_worker.M           = M;
        gpu_worker.P           = P;
        gpu_worker.R           = R;
        gpu_worker.p_refs      = p_refs;
        gpu_worker.use_halves  = p_info->use_halves;
        gpu_worker.cc_type     = p_info->cc_type;
        gpu_worker.pad_type    = pad_type;
        gpu_worker.phase_flip  = p_info->phase_flip;
        gpu_worker.max_K       = max_K;
        gpu_worker.ssnr.x      = p_info->ssnr_F;
        gpu_worker.ssnr.y      = p_info->ssnr_S;
        gpu_worker.off_par.x   = p_info->off_x;
        gpu_worker.off_par.y   = p_info->off_y;
        gpu_worker.off_par.z   = p_info->off_z;
        gpu_worker.off_par.w   = p_info->off_s;
        gpu_worker.bandpass.x  = fmax(bp_scale*p_info->fpix_min-bp_pad,0.0);
        gpu_worker.bandpass.y  = fmin(bp_scale*p_info->fpix_max+bp_pad,((float)NP)/2);
        gpu_worker.bandpass.z  = bp_scale*sqrt(p_info->fpix_roll);
        gpu_worker.def_range   = p_info->def_range;
        gpu_worker.def_step    = p_info->def_step;
        gpu_worker.ang_range   = p_info->ang_range;
        gpu_worker.ang_step    = p_info->ang_step;
        gpu_worker.ph_shft_range = p_info->phase_shift_rad_span;
        gpu_worker.ph_shft_step  = p_info->phase_shift_rad_step;
        gpu_worker.offset_sigma  = p_info->offset_sigma;
        gpu_worker.defocus_sigma = p_info->defocus_sigma;
        gpu_worker.phase_sigma   = p_info->phase_sigma;
        gpu_worker.astigmatism = p_info->refine_astig;
        gpu_worker.p_stats     = p_stats;
        gpu_worker.p_covar     = p_covar;
        gpu_worker.start();
    }

    void crop_loop(DoubleBufferHandler&stack_buffer,GPU::Stream&stream) {
        stack_buffer.WO_sync(EMPTY);
        for(int i=worker_id;i<p_ptcls->n_ptcl;i+=p_info->n_threads) {
            work_progress++;
            work_accumul++;
            CtfRefBuffer*ptr = (CtfRefBuffer*)stack_buffer.WO_get_buffer();
            p_ptcls->get(ptr->ptcl,i);
            ptr->ptcl_gix = ptcl_offset + i;
            read_defocus(ptr);
            crop_substack(ptr,ptr->ptcl.ref_cix());
            if( check_substack(ptr) ) {
                upload(ptr,stream.strm);
                stream.sync();
                stack_buffer.WO_sync(READY);
            }
        }
        stack_buffer.WO_sync(DONE);
    }

    void read_defocus(CtfRefBuffer*ptr) {
        ptr->K = p_tomo->stk_dim.z;

        float lambda = Math::get_lambda( p_tomo->KV );

        ptr->ctf_vals.AC = p_tomo->AC;
        ptr->ctf_vals.CA = sqrt(1-p_tomo->AC*p_tomo->AC);
        ptr->ctf_vals.apix = p_tomo->pix_size;
        ptr->ctf_vals.LambdaPi = M_PI*lambda;
        ptr->ctf_vals.CsLambda3PiH = lambda*lambda*lambda*(p_tomo->CS*1e7)*M_PI/2;

        memcpy( (void*)(ptr->c_def.ptr), (const void*)(ptr->ptcl.def), sizeof(Defocus)*ptr->K  );

        for(int k=0;k<ptr->K;k++) {
            if( ptr->c_def.ptr[k].max_res > 0 ) {
                ptr->c_def.ptr[k].max_res = ((float)NP)*p_tomo->pix_size/ptr->c_def.ptr[k].max_res;
                ptr->c_def.ptr[k].max_res = min(ptr->c_def.ptr[k].max_res+bp_pad,(float)NP/2);
            }
        }
    }

    void crop_substack(CtfRefBuffer*ptr,const int r) {

        V3f pt_space,pt_tomo,pt_crop;
        M33f R_2D,R_base,R_gpu;

        ptr->r_ix = (p_info->use_halves)?
                        2*r + (ptr->ptcl.half_id()-1): // True
                        r;                             // False
        ptr->class_ix = r;   // index into ali_eu/ali_cc; was previously left uninitialized

        pt_space = ptr->ptcl.pos3d(r);
        pt_tomo  = p_tomo->to_tomo(pt_space);

        for(int k=0;k<ptr->K;k++) {
            
            if( ptr->ptcl.prj_w[k] > 0 ) {

                Math::eZYZ_Rmat(R_2D,ptr->ptcl.prj_eu[k]);
                R_base = R_2D * p_tomo->R[k];

                if( p_tomo->pix_size == 0 ) { ptr->c_ali.ptr[k].w = 0; continue; }
                pt_crop = p_tomo->to_stack( p_tomo->project(pt_tomo,k,ptr->ptcl.shift2d(k)) );

                /// Get subpixel shift and setup data for upload to GPU
                ptr->c_ali.ptr[k].t.x = (pt_crop(0) - floor(pt_crop(0)));
                ptr->c_ali.ptr[k].t.y = (pt_crop(1) - floor(pt_crop(1)));
                ptr->c_ali.ptr[k].t.z = 0;
                ptr->c_ali.ptr[k].w = ptr->ptcl.prj_w[k];
                R_gpu = R_base.transpose();
                Math::set( ptr->c_ali.ptr[k].R, R_gpu );

                /// Crop
                if( !ss_cropper.crop(ptr->c_stk.ptr+(k*N*N),ptr->c_pad.ptr[k],p_stack,pt_crop,k,ptr->ptcl.ptcl_id(),r) )
                    ptr->c_ali.ptr[k].w = 0;
            }
            else {
                ptr->c_ali.ptr[k].w = 0;
            }
        }
    }

    bool check_substack(CtfRefBuffer*ptr) {
        bool rslt = false;
        for(int k=0;k<ptr->K;k++) {
            if( ptr->c_ali.ptr[k].w > 0 )
                rslt = true;
        }
        return rslt;
    }

    void upload(CtfRefBuffer*ptr,cudaStream_t&strm) {
        GPU::upload_async(ptr->g_stk.ptr,ptr->c_stk.ptr,N*N*max_K,strm);
        GPU::upload_async(ptr->g_pad.ptr,ptr->c_pad.ptr,max_K    ,strm);
        GPU::upload_async(ptr->g_ali.ptr,ptr->c_ali.ptr,max_K    ,strm);
        GPU::upload_async(ptr->g_def.ptr,ptr->c_def.ptr,max_K    ,strm);
    }

};

class CtfRefinerPool : public PoolCoordinator {

public:
    CtfRefRdrWorker  *workers;
    ArgsCtfRef::Info *p_info;
    WorkerCommand    w_cmd;
    RefMap           *p_refs;
    std::vector<float> local_radii;
    int max_K;
    int N;
    int M;
    int R;
    int P;
    int n_ptcls;
    int NP;
    int MP;

    ProgressReporter progress;

    CtfStats *p_stats;     /// CTF statistics, NULL when disabled
    AliStats *p_covar;     /// evidence at the solution, NULL when disabled
    uint8    *ptcls_base;  /// p_raw of this node's particle list (offsets of the per-tomogram subsets)

    void set_stats(CtfStats*stats,uint8*base) {
        p_stats    = stats;
        ptcls_base = base;
    }

    void set_covar(AliStats*covar,uint8*base) {
        p_covar    = covar;
        ptcls_base = base;
    }

    CtfRefinerPool(ArgsCtfRef::Info*info,References*in_p_refs,int in_max_K,int num_ptcls,StackReader&stkrdr,int in_num_threads)
     : PoolCoordinator(stkrdr,in_num_threads),
       w_cmd(2*in_num_threads+1),
       progress("    Refining particles CTF",num_ptcls)
    {
        workers  = new CtfRefRdrWorker[in_num_threads];
        p_info   = info;
        p_stats    = NULL;
        p_covar    = NULL;
        ptcls_base = NULL;
        max_K    = in_max_K;
        n_ptcls  = num_ptcls;
        N = info->box_size;
        M = (N/2)+1;
        P = info->pad_size;
        NP = N+P;
        MP = (NP/2)+1;

        if( cc_type_whitens_reference(info->cc_type) )
            load_reference_spectral_weighted(in_p_refs,info->p_gpu[0]);
        else
            load_references(in_p_refs);

        if( info->norm_type == LOCAL_NORM )
            print_local_radii(local_radii);
    }

    ~CtfRefinerPool() {
        delete [] p_refs;
        delete [] workers;
    }

protected:
    void load_references(References*in_p_refs) {
        R = in_p_refs->num_refs;
        p_refs = new RefMap[R];
        for(int r=0;r<R;r++) {
            p_refs[r].load(in_p_refs->at(r));
            if( p_info->norm_type == LOCAL_NORM )
                local_radii.push_back( p_refs[r].local_radius() );
        }
    }

    /// Applies the CFSC spectral whitening to a single masked volume in place:
    ///     mask * IFFT3( CFSC( FFT3( mask*vol ) ) )
    /// so the per-orientation projections are already spectrally weighted and
    /// the soft mask edge is preserved (the mask is the last real-space
    /// operation before the linear projection).
    void spectral_weight_volume(single*vol,single*mask,uint32 numel,float pix_size,int r,
                                GPU::GArrSingle&g_real,GPU::GArrSingle2&g_fourier,
                                GpuFFT::FFT3D&fft3,GpuFFT::IFFT3D&ifft3,
                                RadialAverager&radial,GPU::Stream&stream,
                                dim3 blk,dim3 grd_r,dim3 grd_c) {

        /// Upload mask*vol and switch to the FFT (corner) layout.
        GPU::upload_async(g_real.ptr,vol,N*N*N,stream.strm);
        stream.sync();
        GpuKernels::fftshift3D<<<grd_r,blk>>>(g_real.ptr,N);

        /// FFT3 -> centered layout -> CFSC spectral weighting.
        fft3.exec(g_fourier.ptr,g_real.ptr);
        GpuKernels::fftshift3D<<<grd_c,blk>>>(g_fourier.ptr,M,N);
        GPU::sync();
        radial.preset_FRC_vol(g_fourier,pix_size,make_float2(p_info->ssnr_F,p_info->ssnr_S));
        GPU::sync();

        /// Back to corner layout -> IFFT3 -> centered map.
        GpuKernels::fftshift3D<<<grd_c,blk>>>(g_fourier.ptr,M,N);
        ifft3.exec(g_real.ptr,g_fourier.ptr);
        GpuKernels::fftshift3D<<<grd_r,blk>>>(g_real.ptr,N);
        GPU::sync();

        /// Download and re-apply normalize_masked: this re-masks the soft edge
        /// and rescales (the IFFT3 N^3 factor is absorbed).
        GPU::download_async(vol,g_real.ptr,N*N*N,stream.strm);
        stream.sync();

        if( !Math::normalize_masked(vol,mask,numel) ) {
            fprintf(stderr,"Error normalizing spectrally-weighted reference %d.\n",r);
            exit(1);
        }
    }

    /// Loads the references applying the CFSC spectral weighting to each
    /// reference map (and, when refining against independent halves, to both
    /// half-maps as well, since those are what gets projected in that mode).
    void load_reference_spectral_weighted(References*in_p_refs,int gpu_id) {
        R = in_p_refs->num_refs;
        p_refs = new RefMap[R];

        GPU::set_device(gpu_id);

        GPU::GArrSingle  g_real;
        GPU::GArrSingle2 g_fourier;
        g_real.alloc( N*N*N );
        g_fourier.alloc( M*N*N );

        GpuFFT::FFT3D  fft3;
        GpuFFT::IFFT3D ifft3;
        fft3.alloc(N);
        ifft3.alloc(N);

        RadialAverager radial(M,N,1);
        GPU::Stream    stream;

        dim3 blk   = GPU::get_block_size_2D();
        dim3 grd_r = GPU::calc_grid_size(blk,N/2,N,N);
        dim3 grd_c = GPU::calc_grid_size(blk,M,N,N/2);

        for(int r=0;r<R;r++) {

            /// Standard load: reads map/mask and applies the first
            /// normalize_masked (the result is mask*vol).
            p_refs[r].load(in_p_refs->at(r));
            if( p_info->norm_type == LOCAL_NORM )
                local_radii.push_back( p_refs[r].local_radius() );

            if( p_refs[r].has_ref_mask() ) {

                if( p_refs[r].has_ref_map() )
                    spectral_weight_volume(p_refs[r].map,p_refs[r].mask,p_refs[r].numel,
                                           p_refs[r].pix_size,r,g_real,g_fourier,fft3,ifft3,
                                           radial,stream,blk,grd_r,grd_c);

                /// In independent-halves mode the per-orientation projections
                /// are taken from half_A/half_B, so they must receive the same
                /// CFSC spectral weighting as the full map.
                if( p_info->use_halves && p_refs[r].has_half_maps() ) {
                    spectral_weight_volume(p_refs[r].half_A,p_refs[r].mask,p_refs[r].numel,
                                           p_refs[r].pix_size,r,g_real,g_fourier,fft3,ifft3,
                                           radial,stream,blk,grd_r,grd_c);
                    spectral_weight_volume(p_refs[r].half_B,p_refs[r].mask,p_refs[r].numel,
                                           p_refs[r].pix_size,r,g_real,g_fourier,fft3,ifft3,
                                           radial,stream,blk,grd_r,grd_c);
                }
            }
        }
    }

    void coord_init() {
        for(int i=0;i<p_info->n_threads;i++) {
            workers[i].p_stats = p_stats;
            workers[i].p_covar = p_covar;
            workers[i].setup_global_data(i,p_refs,R,max_K,p_info,&w_cmd);
            workers[i].ss_cropper.set_local_radii(local_radii);
            workers[i].start();
        }
        progress_start();
    }

    void coord_main(float*stack,ParticlesSubset&ptcls,Tomogram&tomo) {

        w_cmd.presend_sync();
        int offset = 0;
        if( p_stats != NULL )
            offset = p_stats->lo + (int)((ptcls.p_raw - ptcls_base)/ptcls.n_bytes);
        if( p_covar != NULL )
            offset = p_covar->lo + (int)((ptcls.p_raw - ptcls_base)/ptcls.n_bytes);
        for(int i=0;i<p_info->n_threads;i++) {
            workers[i].ptcl_offset = offset;
            workers[i].setup_working_data(stack,proj_stats,&ptcls,&tomo);
        }
        w_cmd.send_command(CtfRefCmd::CTF_REF);

        show_progress(ptcls.n_ptcl);

        w_cmd.send_command(WorkerCommand::BasicCommands::CMD_IDLE);

        /// all the workers are idle here: merge their partial sums of this tomogram
        if( p_stats != NULL )
            p_stats->end_tomo(p_stats->tomo_index(tomo.tomo_id));

    }

    void coord_end() {
        show_done();
        w_cmd.send_command(WorkerCommand::BasicCommands::CMD_END);
        for(int i=0;i<p_info->n_threads;i++) {
            workers[i].wait();
        }
    }

    long count_progress() {
        long count = 0;
        for(int i=0;i<p_info->n_threads;i++) {
            count += workers[i].work_progress;
        }
        return count;
    }

    long count_accumul() {
        long count = 0;
        for(int i=0;i<p_info->n_threads;i++) {
            count += workers[i].work_accumul;
        }
        return count;
    }

    virtual void progress_start() {
        progress.start();
    }

    virtual void show_progress(const int ptcls_in_tomo) {
        int cur_progress=0;
        while( (cur_progress=count_progress()) < ptcls_in_tomo ) {
            int total_progress = count_accumul();
            progress.update(total_progress,cur_progress==0);
            sleep(SUSAN_PROGRESS_POLL_SEC);
        }
    }

    virtual void show_done() {
        progress.finish();
    }

};

#endif /// CTF_REFINER_H


