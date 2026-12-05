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

#ifndef ALIGNER_H
#define ALIGNER_H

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
#include "substack_crop.h"
#include "angles_provider.h"
#include "ref_ali.h"
#include "ali_stats.h"
#include "aligner_args.h"
#include "progress.h"
#include "cc_tracker.h"
#include "dense_reporter.h"
#include <memory>

#include "Eigen/Geometry"
#include <Eigen/Eigenvalues>
using namespace Eigen;

typedef enum {
    ALI_3D=1,
    ALI_2D
} AliCmd;

class AliBuffer {

public:
    GPU::GHostSingle  c_stk;
    GPU::GHostFloat2  c_pad;
    GPU::GHostProj2D  c_ali;
    GPU::GHostDefocus c_def;
    GPU::GArrSingle   g_stk;
    GPU::GArrSingle2  g_pad;
    GPU::GArrProj2D   g_ali;
    GPU::GArrDefocus  g_def;
    GPU::GHostSingle  c_lcc;   /// local_cc weights (N*N per projection)
    GPU::GArrSingle   g_lcc;
    Particle ptcl;
    CtfConst ctf_vals;
    int K;
    int r_ix;
    int class_ix;
    int ptcl_gix;   /// global particle index (rows of AliStats)
    int tomo_pos_x;
    int tomo_pos_y;
    int tomo_pos_z;

    float crowther_limit;

    AliBuffer(int N,int max_k,bool local_cc=false) {
        c_stk.alloc(N*N*max_k);
        g_stk.alloc(N*N*max_k);
        if( local_cc ) {
            c_lcc.alloc(N*N*max_k);
            g_lcc.alloc(N*N*max_k);
        }
        c_pad.alloc(max_k);
        g_pad.alloc(max_k);
        c_ali.alloc(max_k);
        g_ali.alloc(max_k);
        c_def.alloc(max_k);
        g_def.alloc(max_k);
        K = 0;
    }

    ~AliBuffer() {
    }

    void set_tomo_pos(const V3f&pos_tomo,const V3f&tomo_center,const float pix_size) {
        V3f tmp = (pos_tomo/pix_size) + tomo_center;
        tomo_pos_x = (int)roundf( tmp(0) );
        tomo_pos_y = (int)roundf( tmp(1) );
        tomo_pos_z = (int)roundf( tmp(2) );
    }
};

class AliGpuWorker : public Worker {

public:
    int gpu_ix;
    int N;
    int M;
    int P;
    int R;
    int pad_type;
    int ctf_type;
    int cc_type;
    int cc_stats;
    int max_K;
    bool ali_halves;
    bool local_cc;
    float dilate;
    int   dilate_radius;
    float3 bandpass;
    float2 ssnr; /// x=F; y=S;
    DoubleBufferHandler *p_buffer;
    RefMap              *p_refs;

    const char*psym;
    float2 cone; /// x=range; y=step
    float2 inplane; /// x=range; y=step
    float  angle_sigma; /// Gaussian prior σ (degrees) on cone polar + in-plane deviation; 0 ⇒ disabled
    float  offset_sigma; /// Gaussian prior σ (pixels) on translation magnitude; 0 ⇒ disabled
    uint32 ref_level;
    uint32 ref_factor;
    uint32 off_type;
    uint32 off_space;
    float4 off_par;

    bool drift2D;
    bool drift3D;

    AnglesProvider ang_prov;
    int max_ang;

    int         ali_type;
    int         output_type;
    int         dense_reduce;
    int         dense_bin;
    const char *output;
    AliStats   *p_stats;   /// 2D statistics (output_type alignment_stats), NULL when disabled

    AliGpuWorker() {
        p_stats = NULL;
    }

    ~AliGpuWorker() {
    }

protected:
    int NP;
    int MP;
    std::vector<single> max_cc;
    std::vector<single> ite_cc;
    std::vector<int>    ite_idx;
    std::vector<single> cc_placeholder;
    std::vector<M33f>   R_lvl;
    std::vector<M33f>   R_cum;
    std::vector<float>  prior_pen;
    std::vector<float>  noise_tmp;
    std::vector<float>  st_row;                 /// raw CC row (not weighted) of the statistics
    PeakStats::Workspace st_ws;
    std::vector<float>  cov_c0, cov_cs;         /// alignment_covar: best raw CC at the solution and at +-step
    bool                use_prior;
    std::unique_ptr<CcTrackerAlignment>    cc_tracker;
    std::unique_ptr<CcTrackerAlignmentArr> cc_tracker_arr;
    std::unique_ptr<DenseVolumes>          dense_vol;
    std::unique_ptr<CsvReporter>           csv_rep;

    void main() {

        NP = N+P;
        MP = (NP/2)+1;

        GPU::set_device(gpu_ix);

        /// Lookup table for the Kaiser-Bessel extraction kernel; per-device, so
        /// it has to follow set_device and precede any extract_stk_kb launch.
        GpuKernelsVol::init_kb_lut();

        int current_cmd;
        GPU::Stream stream;
        stream.configure();

        AliSubstack ss_data(M,N,max_K,P,stream);

        AliData ali_data(MP,NP,max_K,off_par,off_type,stream,dilate,dilate_radius);

        /// Alignment priors: scaled per projection (2D) or particle (3D) by the CC noise on a ring outside the peak
        /// (see prior_lambda in cc_tracker.h).
        use_prior = (angle_sigma > 0 || offset_sigma > 0) && output_type != ALI_OUTPUT_DENSE;
        if( use_prior || output_type == ALI_OUTPUT_ALIGNMENT_COVAR ) {
            ali_data.set_noise_ring(ali_type,bandpass.y);
            if( ali_data.n_noise == 0 ) {
                if( worker_id == 0 )
                    fprintf(stderr,"Warning: no room for the noise ring of the alignment priors / covariance in box %d; "
                                   "priors disabled, lambda NaN.\n",NP);
                use_prior = false;
            }
            noise_tmp.resize(ali_data.n_noise);
        }

        RadialAverager rad_avgr(MP,NP,max_K);

        if( output_type == ALI_OUTPUT_DENSE ) {
            if( ali_type == 3 ) {
                dense_vol.reset(new DenseVolumes(ali_data.c_pts,ali_data.n_pts,dense_reduce,dense_bin));
            }
            else {
                csv_rep.reset(new CsvReporter(ali_data.c_pts,ali_data.n_pts,worker_id,output));
                max_cc.resize(max_K);
                ite_cc.resize(max_K);
                ite_idx.resize(max_K);
                cc_placeholder.resize(max_K*ali_data.n_pts);
            }
        }
        else {
            if( ali_type == 3 ) {
                cc_tracker.reset(new CcTrackerAlignment((CcStatsType_t)cc_stats,ali_data.c_pts,ali_data.n_pts,offset_sigma));
            }
            else {
                cc_tracker_arr.reset(new CcTrackerAlignmentArr((CcStatsType_t)cc_stats,max_K,ali_data.c_pts,ali_data.n_pts,offset_sigma));
                R_lvl.resize(max_K);
                R_cum.resize(max_K);
                prior_pen.resize(max_K);
                if( p_stats != NULL )
                    st_row.resize(ali_data.n_pts);
                if( output_type == ALI_OUTPUT_ALIGNMENT_COVAR ) {
                    cov_c0.resize(max_K);
                    cov_cs.resize(2*max_K);
                }
            }
        }

        GPU::GArrSingle ctf_wgt;
        ctf_wgt.alloc(MP*NP*max_K);

        int num_vols = R;
        if( ali_halves ) num_vols = 2*R;
        AliRef*vols = new AliRef[num_vols];
        allocate_references(vols,rad_avgr);

        ang_prov.cone_range = cone.x;
        ang_prov.cone_step  = cone.y;
        ang_prov.inplane_range = inplane.x;
        ang_prov.inplane_step  = inplane.y;
        ang_prov.refine_factor = ref_factor;
        ang_prov.refine_level  = ref_level;
        ang_prov.set_symmetry(psym);

        max_ang = ang_prov.max_num_angles_any_level();

        GPU::sync();

        while( (current_cmd = worker_cmd->read_command()) >= 0 ) {
            switch(current_cmd) {
                case ALI_3D:
                    align3D(vols,ctf_wgt,ss_data,ali_data,rad_avgr,stream);
                    break;
                case ALI_2D:
                    align2D(vols,ctf_wgt,ss_data,ali_data,rad_avgr,stream);
                    break;
                default:
                    break;
            }
        }

        GPU::sync();
        csv_rep.reset();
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

        if( ali_halves ) {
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

        dim3 blk  = GPU::get_block_size_2D();
        dim3 grd  = GPU::calc_grid_size(blk,N,N,N);
        dim3 grdP = GPU::calc_grid_size(blk,NP,NP,NP);
        
        GpuKernels::load_pad<<<grd,blk>>>(g_pad.ptr,g_raw.ptr,pad,ss_raw,ss_pad);
        GpuKernelsVol::grid_correct_kb_fwd<<<grdP,blk>>>(g_pad.ptr,NP);
    }

    void exec_fft3(GPU::GArrSingle2&g_fou,GPU::GArrSingle&g_pad,GpuFFT::FFT3D&fft3) {
        dim3 blk  = GPU::get_block_size_2D();
        dim3 grdR = GPU::calc_grid_size(blk,NP,NP,NP);
        dim3 grdC = GPU::calc_grid_size(blk,MP,NP,NP);
        int3 ss   = make_int3(MP,NP,NP);
        GpuKernels::fftshift3D<<<grdR,blk>>>(g_pad.ptr,NP);
        fft3.exec(g_fou.ptr,g_pad.ptr);
        GpuKernels::sampling_correction_3D<<<grdC,blk>>>(g_fou.ptr,2.0,MP,NP);
        GpuKernels::fftshift3D<<<grdC,blk>>>(g_fou.ptr,MP,NP);
        GpuKernels::divide<<<grdC,blk>>>(g_fou.ptr,NP*NP*NP,ss);
    }

    void align3D(AliRef*vols,GPU::GArrSingle&ctf_wgt,AliSubstack&ss_data,AliData&ali_data,RadialAverager&rad_avgr,GPU::Stream&stream) {
        p_buffer->RO_sync();
        while( p_buffer->RO_get_status() > DONE ) {
            if( p_buffer->RO_get_status() == READY ) {
                AliBuffer*ptr = (AliBuffer*)p_buffer->RO_get_buffer();
                create_ctf(ctf_wgt,ptr,stream);
                add_data(ss_data,ctf_wgt,ptr,rad_avgr,true,stream);
                if( output_type == ALI_OUTPUT_DENSE )
                    angular_search_dense(vols[ptr->r_ix],ss_data,ctf_wgt,ptr,ali_data,rad_avgr,stream);
                else
                    angular_search_3D(vols[ptr->r_ix],ss_data,ctf_wgt,ptr,ali_data,rad_avgr,stream);
                stream.sync();
            }
            p_buffer->RO_sync();
        }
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

    void debug_ctf_stack(const char*filename,GPU::GArrSingle&g_real,GPU::Stream&stream) {
        GPU::GHostSingle buffer;
        buffer.alloc(MP*NP*max_K);
        GPU::download_async(buffer.ptr,g_real.ptr,MP*NP*max_K,stream.strm);
        stream.sync();
        Mrc::write(buffer.ptr,MP,NP,max_K,filename);
    }

    void align2D(AliRef*vols,GPU::GArrSingle&ctf_wgt,AliSubstack&ss_data,AliData&ali_data,RadialAverager&rad_avgr,GPU::Stream&stream) {
        p_buffer->RO_sync();
        while( p_buffer->RO_get_status() > DONE ) {
            if( p_buffer->RO_get_status() == READY ) {
                AliBuffer*ptr = (AliBuffer*)p_buffer->RO_get_buffer();
                create_ctf(ctf_wgt,ptr,stream);
                add_data(ss_data,ctf_wgt,ptr,rad_avgr,false,stream);
                if( output_type == ALI_OUTPUT_DENSE )
                    angular_search_csv(vols[ptr->r_ix],ss_data,ctf_wgt,ptr,ali_data,rad_avgr,stream);
                else
                    angular_search_2D(vols[ptr->r_ix],ss_data,ctf_wgt,ptr,ali_data,rad_avgr,stream);
                stream.sync();
            }
            p_buffer->RO_sync();
        }
    }

    void create_ctf(GPU::GArrSingle&ctf_wgt,AliBuffer*ptr,GPU::Stream&stream) {
        int3 ss = make_int3(MP,NP,ptr->K);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd = GPU::calc_grid_size(blk,MP,NP,ptr->K);
        GpuKernelsCtf::create_ctf<<<grd,blk,0,stream.strm>>>(ctf_wgt.ptr,ptr->ctf_vals,ptr->g_def.ptr,false,ss);
    }

    float total_proj_weight(AliBuffer*ptr) {
        float w_total=0;
        for(int k=0;k<ptr->K;k++)
            w_total += ptr->c_ali.ptr[k].w;
        return w_total;
    }

    void add_data(AliSubstack&ss_data,GPU::GArrSingle&ctf_wgt,AliBuffer*ptr,RadialAverager&rad_avgr,bool apply_wbp_ramp,GPU::Stream&stream) {

        /// Steps:
        /// - [optional] Pad the substack [gaussian or zero padding].
        /// - Add the data to the substack.
        /// - [optional] Correct CTF [with or without SSNR].
        /// - [optional] Apply spectral weighting [CFSC or CFSC+SSNR].
        /// - Apply dose weighting/exposure filtering.
        /// - [3D only] Apply the substack half of the WBP ramp, sqrt(w).
        /// - Normalize substacks energy (per projection).
        /// - Apply bandpass.
        ///
        /// The normalize/bandpass order is deliberate: normalizing BEFORE the
        /// bandpass leaves the projection with the norm that survives the band,
        /// so a narrower bandpass yields a smaller CC. The ramp therefore has to
        /// go before the normalization too, otherwise it would need a second
        /// normalization after it and that would undo the bandpass dependence.

        if( pad_type == PAD_ZERO     ) ss_data.pad_zero  (stream);
        if( pad_type == PAD_GAUSSIAN ) ss_data.pad_normal(ptr->g_pad,ptr->K,stream);

        ss_data.add_data(ptr->g_stk,ptr->g_ali,ptr->K,stream);

        if( ctf_type == ALI_CTF_PHASE_FLIP )       ss_data.correct_phase_flip (ptr->ctf_vals,ctf_wgt,ptr->g_def,ptr->K,stream);
        if( ctf_type == ALI_CTF_ON_SUBSTACK )      ss_data.correct_wiener     (ptr->ctf_vals,ctf_wgt,ptr->g_def,ptr->K,stream);
        if( ctf_type == ALI_CTF_ON_SUBSTACK_SSNR ) ss_data.correct_wiener_ssnr(ptr->ctf_vals,ctf_wgt,ptr->g_def,ssnr,ptr->K,stream);

        if( cc_type_whitens_substack(cc_type) ) {
            rad_avgr.calculate_FRC(ss_data.ss_fourier,ptr->K,stream);
            if( ctf_type == ALI_CTF_ON_SUBSTACK_SSNR )
                rad_avgr.apply_FRC(ss_data.ss_fourier,ptr->K,stream);
            else
                rad_avgr.apply_FRC(ss_data.ss_fourier,ptr->ctf_vals,ssnr,ptr->K,stream);
        }

        ss_data .apply_exposure_filt(ptr->ctf_vals,ptr->g_def,ptr->K,stream);

        if( apply_wbp_ramp )
            ss_data.apply_radial_wgt_sqrt(ptr->g_ali,total_proj_weight(ptr),ptr->crowther_limit,ptr->K,stream);

        rad_avgr.normalize_stacks(ss_data.ss_fourier,ptr->K,stream);
        ss_data .apply_bandpass(ptr->g_def,bandpass,ptr->K,stream);
    }

    void print_R(GPU::GArrProj2D&g_ali,int k,GPU::Stream&stream) {
        dim3 blk;
        dim3 grd;
        blk.x = 1024;
        blk.y = 1;
        blk.z = 1;
        grd.x = GPU::div_round_up(9*k,1024);
        grd.y = 1;
        grd.z = 1;
        GpuKernels::print_proj2D<<<grd,blk,0,stream.strm>>>(g_ali.ptr,k);
        stream.sync();
    }

    /// Steps per orientation:
    /// - Calculate new rotation matrices.
    /// - Project the reference.
    /// - [optional] Apply FRC-based spectral weighting and bandpass.
    /// - [optional] Apply CTF.
    /// - [3D] Apply the reference half of the WBP ramp, sqrt(w).
    /// - Normalize reference projections.
    /// - Multiply in fourier space, [dilate 0] KB prefilter, invert to real space.
    void correlate_3D(AliRef&vol,AliSubstack&ss_data,GPU::GArrSingle&ctf_wgt,AliBuffer*ptr,AliData&ali_data,RadialAverager&rad_avgr,
                      const M33f&R_tmp,const float w_total,const bool to_host,GPU::Stream&stream,const bool noise=false) {
        Rot33 Rot;
        Math::set(Rot,R_tmp);

        ali_data.rotate_reference(Rot,ptr->g_ali,ptr->K,stream);
        ali_data.project(vol.ref,ptr->g_def,bandpass,ptr->K,stream);

        if( ctf_type == ALI_CTF_ON_REFERENCE )
            ali_data.multiply(ctf_wgt,ptr->K,stream);

        ali_data.apply_radial_wgt_sqrt(ptr->g_ali,w_total,ptr->crowther_limit,ptr->K,stream);

        rad_avgr.normalize_stacks(ali_data.prj_c,ptr->K,stream);

        ali_data.multiply(ss_data.ss_fourier,ptr->K,stream);

        if( dilate == 0 )
            ali_data.kb_prefilter(ptr->K,stream);

        ali_data.invert_fourier(ptr->K,stream);

        if( local_cc )
            ali_data.apply_local_cc(ptr->g_lcc,N,P/2,ptr->K,stream);

        Rot33 R_spc;
        if( off_space == REFERENCE_SPACE )
            Math::set(R_spc,R_tmp);
        else
            Math::set(R_spc,M33f::Identity());

        ali_data.sparse_reconstruct(ptr->g_ali,R_spc,ptr->K,stream,to_host);
        if( noise )
            ali_data.sparse_reconstruct_noise(ptr->g_ali,R_spc,ptr->K,stream);
    }

    void correlate_2D(AliRef&vol,AliSubstack&ss_data,GPU::GArrSingle&ctf_wgt,AliBuffer*ptr,AliData&ali_data,RadialAverager&rad_avgr,
                      Rot33&Rot,const bool per_projection,GPU::Stream&stream) {
        if( per_projection )
            ali_data.rotate_projections_lvl(Rot,ptr->g_ali,ptr->K,stream);
        else
            ali_data.rotate_projections(Rot,ptr->g_ali,ptr->K,stream);
        ali_data.project(vol.ref,ptr->g_def,bandpass,ptr->K,stream);

        if( ctf_type == ALI_CTF_ON_REFERENCE )
            ali_data.multiply(ctf_wgt,ptr->K,stream);

        rad_avgr.normalize_stacks(ali_data.prj_c,ptr->K,stream);

        ali_data.multiply(ss_data.ss_fourier,ptr->K,stream);

        if( dilate == 0 )
            ali_data.kb_prefilter(ptr->K,stream);

        ali_data.invert_fourier(ptr->K,stream);

        if( local_cc )
            ali_data.apply_local_cc(ptr->g_lcc,N,P/2,ptr->K,stream);
    }

    void angular_search_3D(AliRef&vol,AliSubstack&ss_data,GPU::GArrSingle&ctf_wgt,AliBuffer*ptr,AliData&ali_data,RadialAverager&rad_avgr,GPU::Stream&stream) {

        M33f R_lvl = Eigen::MatrixXf::Identity(3,3);
        M33f R_ite,R_ali;

        Math::eZYZ_Rmat(R_ali,ptr->ptcl.ali_eu[ptr->class_ix]);

        /// Reference half of the split WBP ramp; constant across orientations.
        const float w_total = total_proj_weight(ptr);

        cc_tracker->clear();
        if( use_prior ) {
            correlate_3D(vol,ss_data,ctf_wgt,ptr,ali_data,rad_avgr,R_ali.transpose(),w_total,true,stream,true);
            stream.sync();
            memcpy(noise_tmp.data(),ali_data.c_noise_cc,sizeof(float)*ali_data.n_noise);
            cc_tracker->set_lambda(prior_lambda(noise_tmp.data(),ali_data.n_noise,ali_data.c_cc,ali_data.n_pts));
        }
        int lvl = 0;
        for( ang_prov.levels_init(); ang_prov.levels_available(); ang_prov.levels_next(), lvl++ ) {
            if( lvl > 0 )
                cc_tracker->next_level();
            for( ang_prov.sym_init(); ang_prov.sym_available(); ang_prov.sym_next() ) {
                for( ang_prov.cone_init(); ang_prov.cone_available(); ang_prov.cone_next() ) {
                    for( ang_prov.inplane_init(); ang_prov.inplane_available(); ang_prov.inplane_next() ) {

                        ang_prov.get_current_R(R_ite);
                        correlate_3D(vol,ss_data,ctf_wgt,ptr,ali_data,rad_avgr,(R_ali*R_lvl*R_ite).transpose(),w_total,true,stream);

                        /// Orientation prior on the cumulative deviation from the previous pose, cone and in-plane
                        /// (cc_tracker.h); 0 when angle_sigma <= 0.
                        const M33f  R_cum = R_lvl*R_ite;
                        const float pen   = orientation_prior_pen_deg(cone_theta_deg(R_cum)   ,angle_sigma)
                                          + orientation_prior_pen_deg(inplane_theta_deg(R_cum),angle_sigma);

                        cc_tracker->push(ali_data.c_cc,ali_data.n_pts,R_cum,pen);
                    } // INPLANE
                } // CONE
            } // SYMMETRY
            R_lvl = cc_tracker->get_rot();
        } // REFINE

        update_particle_3D( ptr->ptcl,
                           cc_tracker->get_rot(),cc_tracker->get_vec(),cc_tracker->get_cc(),
                           ptr->class_ix,ptr->ctf_vals.apix);
    }

    /// output_type dense, 3D: level-0 search, the CC stays on the GPU (DenseVolumes); the angle
    /// index follows the order of DenseIO::write_manifest's angle table.
    void angular_search_dense(AliRef&vol,AliSubstack&ss_data,GPU::GArrSingle&ctf_wgt,AliBuffer*ptr,AliData&ali_data,RadialAverager&rad_avgr,GPU::Stream&stream) {

        M33f R_ite,R_ali;
        Math::eZYZ_Rmat(R_ali,ptr->ptcl.ali_eu[ptr->class_ix]);
        const float w_total = total_proj_weight(ptr);

        dense_vol->clear(stream);
        int ang = 0;
        for( ang_prov.levels_init(); ang_prov.levels_available(); ang_prov.levels_next() ) {
            for( ang_prov.sym_init(); ang_prov.sym_available(); ang_prov.sym_next() ) {
                for( ang_prov.cone_init(); ang_prov.cone_available(); ang_prov.cone_next() ) {
                    for( ang_prov.inplane_init(); ang_prov.inplane_available(); ang_prov.inplane_next(), ang++ ) {
                        ang_prov.get_current_R(R_ite);
                        correlate_3D(vol,ss_data,ctf_wgt,ptr,ali_data,rad_avgr,(R_ali*R_ite).transpose(),w_total,false,stream);
                        dense_vol->update(ali_data.g_cc.ptr,ang,stream);
                    }
                }
            }
        }

        dense_vol->save(output,ptr->ptcl.tomo_id(),ptr->ptcl.ptcl_id(),ptr->tomo_pos_x,ptr->tomo_pos_y,ptr->tomo_pos_z,ptr->ctf_vals.apix,stream);
    }

    void angular_search_2D(AliRef&vol,AliSubstack&ss_data,GPU::GArrSingle&ctf_wgt,AliBuffer*ptr,AliData&ali_data,RadialAverager&rad_avgr,GPU::Stream&stream) {
        
        Rot33 Rot;
        M33f  R_ite,R_ali;

        Math::eZYZ_Rmat(R_ali,ptr->ptcl.ali_eu[ptr->class_ix]);

        Math::set(Rot,R_ali.transpose());
        ali_data.pre_rotate_reference(Rot,ptr->g_ali,ptr->K,stream);

        cc_tracker_arr->clear(ptr->K);
        if( use_prior ) {
            Math::set(Rot,M33f::Identity());
            correlate_2D(vol,ss_data,ctf_wgt,ptr,ali_data,rad_avgr,Rot,false,stream);
            ali_data.download_cc(ptr->g_ali,ptr->K,stream);
            ali_data.download_noise_cc(ptr->g_ali,ptr->K,stream);
            stream.sync();
            for(int i=0;i<ptr->K;i++) {
                memcpy(noise_tmp.data(),ali_data.c_noise_cc+i*ali_data.n_noise,sizeof(float)*ali_data.n_noise);
                cc_tracker_arr->set_lambda(i,prior_lambda(noise_tmp.data(),ali_data.n_noise,ali_data.c_cc+i*ali_data.n_pts,ali_data.n_pts));
            }
        }
        if( output_type == ALI_OUTPUT_ALIGNMENT_STATS ) {
            sequential_search_2D(vol,ss_data,ctf_wgt,ptr,ali_data,rad_avgr,stream);
        }
        else {
            int lvl = 0;
            for( ang_prov.levels_init(); ang_prov.levels_available(); ang_prov.levels_next(), lvl++ ) {
                if( lvl > 0 )
                    cc_tracker_arr->next_level();
                for(int i=0;i<ptr->K;i++) {
                    R_lvl[i] = cc_tracker_arr->get_rot(i);
                    Math::set(ali_data.c_lvl[i],R_lvl[i].transpose());
                }
                ali_data.upload_level_rotations(ptr->K,stream);
                for( ang_prov.sym_init(); ang_prov.sym_available(); ang_prov.sym_next() ) {
                    for( ang_prov.cone_init(); ang_prov.cone_available(); ang_prov.cone_next() ) {
                        for( ang_prov.inplane_init(); ang_prov.inplane_available(); ang_prov.inplane_next() ) {

                            ang_prov.get_current_R(R_ite);
                            Math::set(Rot,R_ite.transpose());
                            correlate_2D(vol,ss_data,ctf_wgt,ptr,ali_data,rad_avgr,Rot,true,stream);
                            ali_data.download_cc(ptr->g_ali,ptr->K,stream);

                            /// Orientation prior on the deviation from the previous per-tilt pose, cone and in-plane
                            /// (cc_tracker.h); 0 when angle_sigma <= 0.
                            for(int i=0;i<ptr->K;i++) {
                                R_cum[i]     = R_lvl[i]*R_ite;
                                prior_pen[i] = orientation_prior_pen_deg(cone_theta_deg(R_cum[i])   ,angle_sigma)
                                             + orientation_prior_pen_deg(inplane_theta_deg(R_cum[i]),angle_sigma);
                            }

                            cc_tracker_arr->push(ali_data.c_cc,ali_data.n_pts,R_cum.data(),prior_pen.data());
                        } // INPLANE
                    } // CONE
                } // SYMMETRY
            } // REFINE
        }

        if( output_type == ALI_OUTPUT_ALIGNMENT_COVAR && p_stats != NULL )
            covar_2D(vol,ss_data,ctf_wgt,ptr,ali_data,rad_avgr,stream);

        single cc_acc=0,wgt_acc=0,cc_cur=0;
        for(int i=0;i<ptr->K;i++) {
            if( ptr->ptcl.prj_w[i] <= 0 )
                continue;

            if( ptr->c_ali.ptr[i].w <= 0 ) {
                ptr->ptcl.prj_cc[i] = 0;
                continue;
            }

            cc_cur   = cc_tracker_arr->get_cc(i);
            cc_acc  += cc_cur;
            wgt_acc += ptr->ptcl.prj_w[i];
            update_particle_2D(ptr->ptcl,
                               cc_tracker_arr->get_rot(i),cc_tracker_arr->get_vec(i),cc_cur,
                               i,ptr->ctf_vals.apix);
        }
        ptr->ptcl.ali_cc[ptr->class_ix] = cc_acc/fmax(wgt_acc,1.0);
    }

    /// output_type alignment_covar: the evidence at the solution of the search, per projection: the raw CC map (not
    /// weighted by prj_w, no priors) at the best orientation (PeakStats fields), lambda of its noise ring (cc_tracker.h)
    /// and the curvature of the best raw CC over the offsets about detector x, y and z (right of the solution, as the
    /// search) by finite differences at +- the finest step of each searched axis (ali_stats.h).
    void covar_2D(AliRef&vol,AliSubstack&ss_data,GPU::GArrSingle&ctf_wgt,AliBuffer*ptr,AliData&ali_data,RadialAverager&rad_avgr,GPU::Stream&stream) {
        Rot33 Rot;
        const int n_pts = ali_data.n_pts;
        const int n_noise = ali_data.n_noise;
        for(int i=0;i<ptr->K;i++) {
            R_lvl[i] = cc_tracker_arr->get_rot(i);
            Math::set(ali_data.c_lvl[i],R_lvl[i].transpose());
        }
        ali_data.upload_level_rotations(ptr->K,stream);

        Math::set(Rot,M33f::Identity());
        correlate_2D(vol,ss_data,ctf_wgt,ptr,ali_data,rad_avgr,Rot,true,stream);
        ali_data.download_cc(ptr->g_ali,ptr->K,stream);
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
            PeakStats::compute(st_ws,p_stats->particle_row(ptr->ptcl_gix,i),st_row.data(),n_pts,
                               p_stats->pts_x.data(),p_stats->pts_y.data(),p_stats->step,p_stats->excl);
            cov_c0[i] = m;
            if( n_noise > 0 ) {
                for(int j=0;j<n_noise;j++) noise_tmp[j] = ali_data.c_noise_cc[(size_t)i*n_noise+j]/w;
                p_stats->covar_row(ptr->ptcl_gix,i)[0] = prior_lambda(noise_tmp.data(),n_noise,st_row.data(),n_pts);
            }
        }

        for(int ax=0;ax<3;ax++) {
            const float d = p_stats->cov_step[ax];
            if( !(d > 0) ) continue;
            for(int sg=0;sg<2;sg++) {
                V3f axis = V3f::Zero();
                axis(ax) = 1;
                M33f Rd;
                Rd = Eigen::AngleAxisf((sg ? -d : d)*float(M_PI)/180.f,axis);
                Math::set(Rot,Rd.transpose());
                correlate_2D(vol,ss_data,ctf_wgt,ptr,ali_data,rad_avgr,Rot,true,stream);
                ali_data.download_cc(ptr->g_ali,ptr->K,stream);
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
                p_stats->covar_row(ptr->ptcl_gix,i)[1+ax] = (cov_cs[2*i]+cov_cs[2*i+1]-2*cov_c0[i])/(d*d);
            }
        }
    }

    /// output_type alignment_stats: the angles of ArgsAli::stats_angles around the input orientation, the
    /// same for every particle. The tracker gets the input orientation only (offsets); the raw CC rows (not weighted
    /// by prj_w) of every angle go to the group sums (ali_stats.h).
    void sequential_search_2D(AliRef&vol,AliSubstack&ss_data,GPU::GArrSingle&ctf_wgt,AliBuffer*ptr,AliData&ali_data,RadialAverager&rad_avgr,GPU::Stream&stream) {
        Rot33 Rot;
        const int n_pts = ali_data.n_pts;
        for(int a=0;a<p_stats->n_ang;a++) {
            Math::set(Rot,p_stats->ang_R[a].transpose());
            correlate_2D(vol,ss_data,ctf_wgt,ptr,ali_data,rad_avgr,Rot,false,stream);
            ali_data.download_cc(ptr->g_ali,ptr->K,stream);
            if( a == 0 ) {
                for(int i=0;i<ptr->K;i++) {
                    R_cum[i]     = M33f::Identity();
                    prior_pen[i] = 0;
                }
                cc_tracker_arr->push(ali_data.c_cc,n_pts,R_cum.data(),prior_pen.data());
            }
            for(int i=0;i<ptr->K;i++) {
                float w = ptr->c_ali.ptr[i].w;
                if( w <= 0 ) continue;
                const float*c = ali_data.c_cc + (size_t)i*n_pts;
                for(int j=0;j<n_pts;j++) st_row[j] = c[j]/w;
                if( a == 0 ) {
                    PeakStats::compute(st_ws,p_stats->particle_row(ptr->ptcl_gix,i),st_row.data(),n_pts,
                                       p_stats->pts_x.data(),p_stats->pts_y.data(),p_stats->step,p_stats->excl);
                    p_stats->add_group_row(worker_id,ptr->ptcl_gix,i,st_row.data());
                }
                p_stats->add_group_ang(worker_id,ptr->ptcl_gix,i,a,st_row.data());
            }
        }
    }

    /// output_type dense, 2D (legacy CSV): per projection, the CC map of the orientation with the
    /// highest peak. No tracker, no particle update.
    void angular_search_csv(AliRef&vol,AliSubstack&ss_data,GPU::GArrSingle&ctf_wgt,AliBuffer*ptr,AliData&ali_data,RadialAverager&rad_avgr,GPU::Stream&stream) {

        Rot33 Rot;
        M33f  R_ite,R_ali;
        const int n_pts = ali_data.n_pts;

        Math::eZYZ_Rmat(R_ali,ptr->ptcl.ali_eu[ptr->class_ix]);

        std::fill_n(max_cc.data(),ptr->K,-INFINITY);
        std::fill_n(cc_placeholder.data(),ptr->K*n_pts,0.0f);

        Math::set(Rot,R_ali.transpose());
        ali_data.pre_rotate_reference(Rot,ptr->g_ali,ptr->K,stream);

        for( ang_prov.levels_init(); ang_prov.levels_available(); ang_prov.levels_next() ) {
            for( ang_prov.sym_init(); ang_prov.sym_available(); ang_prov.sym_next() ) {
                for( ang_prov.cone_init(); ang_prov.cone_available(); ang_prov.cone_next() ) {
                    for( ang_prov.inplane_init(); ang_prov.inplane_available(); ang_prov.inplane_next() ) {

                        ang_prov.get_current_R(R_ite);
                        Math::set(Rot,R_ite.transpose());
                        correlate_2D(vol,ss_data,ctf_wgt,ptr,ali_data,rad_avgr,Rot,false,stream);
                        ali_data.extract_cc(ite_cc.data(),ite_idx.data(),ptr->g_ali,ptr->K,stream);

                        for(int i=0;i<ptr->K;i++) {
                            if( ite_cc[i] > max_cc[i] ) {
                                max_cc[i] = ite_cc[i];
                                memcpy(cc_placeholder.data()+i*n_pts,ali_data.c_cc+i*n_pts,sizeof(float)*n_pts);
                            }
                        }
                    }
                }
            }
        }

        csv_rep->save(ptr->ptcl.tomo_id(),ptr->ptcl.ref_cix()+1,ptr->ptcl.ptcl_id(),ptr->K,ptr->ptcl.prj_w,cc_placeholder.data());
    }

    void update_particle_3D(Particle&ptcl,const M33f&Rot,const Vec3&t,const single cc, const int ref_ix,const float apix) {

        ptcl.ali_cc[ref_ix] = cc;

        M33f Rprv;
        Math::eZYZ_Rmat(Rprv,ptcl.ali_eu[ref_ix]);
        M33f Rnew = Rprv*Rot;
        Math::Rmat_eZYZ(ptcl.ali_eu[ref_ix],Rnew);

        Vec3 t_store = t;
        if( off_space == REFERENCE_SPACE ) {
            t_store.x = Rnew(0,0)*t.x + Rnew(0,1)*t.y + Rnew(0,2)*t.z;
            t_store.y = Rnew(1,0)*t.x + Rnew(1,1)*t.y + Rnew(1,2)*t.z;
            t_store.z = Rnew(2,0)*t.x + Rnew(2,1)*t.y + Rnew(2,2)*t.z;
        }

        if( drift3D ) {
            ptcl.ali_t[ref_ix].x += t_store.x*apix;
            ptcl.ali_t[ref_ix].y += t_store.y*apix;
            ptcl.ali_t[ref_ix].z += t_store.z*apix;
        }
        else {
            ptcl.ali_t[ref_ix].x = t_store.x*apix;
            ptcl.ali_t[ref_ix].y = t_store.y*apix;
            ptcl.ali_t[ref_ix].z = t_store.z*apix;
        }
    }

    void update_particle_2D(Particle&ptcl,const M33f&Rot,const Vec3&t,const single cc, const int prj_ix,const float apix) {

        if( ptcl.prj_w[prj_ix] > 0 ) {
            ptcl.prj_cc[prj_ix] = cc;

            M33f Rprv;
            Math::eZYZ_Rmat(Rprv,ptcl.prj_eu[prj_ix]);
            M33f Rnew = Rot*Rprv;
            Math::Rmat_eZYZ(ptcl.prj_eu[prj_ix],Rnew);

            if( drift2D ) {
                ptcl.prj_t[prj_ix].x += t.x*apix;
                ptcl.prj_t[prj_ix].y += t.y*apix;
            }
            else {
                ptcl.prj_t[prj_ix].x = t.x*apix;
                ptcl.prj_t[prj_ix].y = t.y*apix;
            }
        }
    }

};

class AliRdrWorker : public Worker {

public:
    ArgsAli::Info   *p_info;
    float           *p_stack;
    ParticlesSubset *p_ptcls;
    Tomogram        *p_tomo;
    RefMap          *p_refs;
    int gpu_ix;
    int max_K;
    int N;
    int M;
    int R;
    int P;
    int pad_type;
    int NP;
    int MP;

    bool drift2D;
    bool drift3D;

    float bp_pad;

    SubstackCrop    ss_cropper;

    AliStats *p_stats;     /// 2D statistics, NULL when disabled
    int       ptcl_offset; /// global index of the first particle of the current tomogram

    AliRdrWorker() {
        p_stats     = NULL;
        ptcl_offset = 0;
    }

    ~AliRdrWorker() {
    }

    void setup_global_data(int id,RefMap*in_p_refs,int in_R,int in_max_K,ArgsAli::Info*info,WorkerCommand*in_worker_cmd) {
        worker_id  = id;
        worker_cmd = in_worker_cmd;

        p_info   = info; 
        // info->n_threads = number_of_gpus * threads_per_gpu, in order to get a gpu index from a worker index we have to make an integer division by threads_per_gpu instead of remainder of the devision by info->n_threads, which will not change id, since id < info->n_threads all the time.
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

        drift2D = true;
        drift3D = true;

        if( info->type == 2 && !info->drift ) drift2D = false;
        if( info->type == 3 && !info->drift ) drift3D = false;

        ss_cropper.init(N,info->norm_type,pad_type,info->lcn_ratio,info->local_cc);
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
        AliBuffer buffer_a(N,max_K,p_info->local_cc > 0);
        AliBuffer buffer_b(N,max_K,p_info->local_cc > 0);
        PBarrier local_barrier(2);
        DoubleBufferHandler stack_buffer((void*)&buffer_a,(void*)&buffer_b,&local_barrier);

        AliGpuWorker gpu_worker;
        init_processing_worker(gpu_worker,&stack_buffer);

        int current_cmd;

        while( (current_cmd = worker_cmd->read_command()) >= 0 ) {
            switch(current_cmd) {
                case ALI_3D:
                    if(p_info->ignore_ref)
                        crop_loop_ignore_ref(stack_buffer,stream);
                    else
                        crop_loop(stack_buffer,stream);
                    break;
                case ALI_2D:  /// one prj_t / prj_eu per particle: refine against its own class only
                    crop_loop_ignore_ref(stack_buffer,stream);
                    break;
                default:
                    break;
            }
        }
        gpu_worker.wait();
    }

    void init_processing_worker(AliGpuWorker&gpu_worker,DoubleBufferHandler*stack_buffer) {
        float bp_scale = ((float)NP)/((float)N);
        bp_pad = bp_scale*p_info->fpix_roll/2;
        gpu_worker.worker_id    = worker_id;
        gpu_worker.worker_cmd   = worker_cmd;
        gpu_worker.gpu_ix       = gpu_ix;
        gpu_worker.p_buffer     = stack_buffer;
        gpu_worker.N            = N;
        gpu_worker.M            = M;
        gpu_worker.P            = P;
        gpu_worker.R            = R;
        gpu_worker.p_refs       = p_refs;
        gpu_worker.pad_type     = pad_type;
        gpu_worker.ali_halves   = p_info->ali_halves;
        gpu_worker.local_cc     = p_info->local_cc > 0;
        gpu_worker.cc_stats     = p_info->cc_stats;
        gpu_worker.cc_type      = p_info->cc_type;
        gpu_worker.ctf_type     = p_info->ctf_type;
        gpu_worker.max_K        = max_K;
        gpu_worker.bandpass.x   = fmax(bp_scale*p_info->fpix_min-bp_pad,0.0);
        gpu_worker.bandpass.y   = fmin(bp_scale*p_info->fpix_max+bp_pad,((float)NP)/2);
        gpu_worker.bandpass.z   = bp_scale*sqrt(p_info->fpix_roll);
        gpu_worker.ssnr.x       = p_info->ssnr_F;
        gpu_worker.ssnr.y       = p_info->ssnr_S;
        gpu_worker.drift2D      = drift2D;
        gpu_worker.drift3D      = drift3D;
        gpu_worker.cone.x       = p_info->cone_range;
        gpu_worker.cone.y       = p_info->cone_step;
        gpu_worker.inplane.x    = p_info->inplane_range;
        gpu_worker.inplane.y    = p_info->inplane_step;
        gpu_worker.angle_sigma  = p_info->angle_sigma;
        gpu_worker.offset_sigma = p_info->offset_sigma;
        gpu_worker.ref_factor   = p_info->refine_factor;
        gpu_worker.ref_level    = p_info->refine_level;
        gpu_worker.off_type     = p_info->off_type;
        gpu_worker.off_space    = p_info->off_space;
        gpu_worker.off_par.x    = p_info->off_x;
        gpu_worker.off_par.y    = p_info->off_y;
        gpu_worker.off_par.z    = p_info->off_z;
        gpu_worker.off_par.w    = p_info->off_s;
        gpu_worker.psym         = p_info->pseudo_sym;
        gpu_worker.ali_type     = p_info->type;
        gpu_worker.output_type  = p_info->output_type;
        gpu_worker.dense_reduce = p_info->dense_reduce;
        gpu_worker.dense_bin    = p_info->dense_bin;
        gpu_worker.output       = p_info->output;
        gpu_worker.dilate       = p_info->dilate;
        gpu_worker.dilate_radius = p_info->dilate_radius;
        gpu_worker.p_stats      = p_stats;
        gpu_worker.start();
    }

    void crop_loop(DoubleBufferHandler&stack_buffer,GPU::Stream&stream) {
        stack_buffer.WO_sync(EMPTY);
        for(int i=worker_id;i<p_ptcls->n_ptcl;i+=p_info->n_threads) {
            for(int r=0;r<R;r++) {
                AliBuffer*ptr = (AliBuffer*)stack_buffer.WO_get_buffer();
                p_ptcls->get(ptr->ptcl,i);
                ptr->ptcl_gix = ptcl_offset + i;
                read_defocus(ptr);
                crop_substack(ptr,r);
                if( check_substack(ptr) ) {
                    upload(ptr,stream.strm);
                    stream.sync();
                    stack_buffer.WO_sync(READY);
                }
            }
            work_progress++;
            work_accumul++;
        }
        stack_buffer.WO_sync(DONE);
    }

    void crop_loop_ignore_ref(DoubleBufferHandler&stack_buffer,GPU::Stream&stream) {
        stack_buffer.WO_sync(EMPTY);
        for(int i=worker_id;i<p_ptcls->n_ptcl;i+=p_info->n_threads) {
            AliBuffer*ptr = (AliBuffer*)stack_buffer.WO_get_buffer();
            p_ptcls->get(ptr->ptcl,i);
            ptr->ptcl_gix = ptcl_offset + i;
            read_defocus(ptr);
            crop_substack(ptr);
            if( check_substack(ptr) ) {
                upload(ptr,stream.strm);
                stream.sync();
                stack_buffer.WO_sync(READY);
            }
            work_progress++;
            work_accumul++;
        }
        stack_buffer.WO_sync(DONE);
    }

    void read_defocus(AliBuffer*ptr) {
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

    void crop_substack(AliBuffer*ptr,const int ref_cix=-1) {
        V3f pt_space,pt_tomo,pt_crop;
        M33f R_2D,R_base,R_gpu;

        ptr->class_ix = (ref_cix<0)?
                            ptr->ptcl.ref_cix(): // True
                            ref_cix;             // False

        ptr->r_ix = (p_info->ali_halves)?
                        2*ptr->class_ix + (ptr->ptcl.half_id()-1): // True
                        ptr->class_ix;                             // False

        pt_space = ptr->ptcl.pos3d(ptr->class_ix,drift3D);
        pt_tomo  = p_tomo->to_tomo(pt_space);
        if( p_info->output_type == ALI_OUTPUT_DENSE && p_info->type == 3 )
            DenseIO::snap_centre(pt_tomo,*p_tomo,p_info->dense_bin);
        ptr->set_tomo_pos(pt_tomo,p_tomo->tomo_center,p_tomo->pix_size);

        float*p_lcc = NULL;
        if( p_info->local_cc > 0 ) {
            p_lcc = ptr->c_lcc.ptr;
            std::fill(p_lcc,p_lcc+(size_t)N*N*ptr->K,1.0f);
        }

        for(int k=0;k<ptr->K;k++) {
            if( ptr->ptcl.prj_w[k] > 0 ) {

                Math::eZYZ_Rmat(R_2D,ptr->ptcl.prj_eu[k]);
                R_base = R_2D * p_tomo->R[k];

                if( p_tomo->pix_size == 0 ) { ptr->c_ali.ptr[k].w = 0; continue; }
                pt_crop = p_tomo->to_stack( p_tomo->project(pt_tomo,k,ptr->ptcl.shift2d(k,drift2D)) );

                /// Get subpixel shift and setup data for upload to GPU
                ptr->c_ali.ptr[k].t.x = (pt_crop(0) - floor(pt_crop(0)));
                ptr->c_ali.ptr[k].t.y = (pt_crop(1) - floor(pt_crop(1)));
                ptr->c_ali.ptr[k].t.z = 0;
                ptr->c_ali.ptr[k].w = ptr->ptcl.prj_w[k];
                R_gpu = R_base.transpose();
                Math::set( ptr->c_ali.ptr[k].R, R_gpu );

                /// Crop
                if( !ss_cropper.crop(ptr->c_stk.ptr+(k*N*N),ptr->c_pad.ptr[k],p_stack,pt_crop,k,ptr->ptcl.ptcl_id(),ref_cix,
                                     p_lcc ? p_lcc+(size_t)k*N*N : NULL) )
                    ptr->c_ali.ptr[k].w = 0;
            }
            else {
                ptr->c_ali.ptr[k].w = 0;
            }
        }

        ptr->crowther_limit = 1/tanf( p_tomo->get_tilt_step_rad() );
    }

    bool check_substack(AliBuffer*ptr) {
        bool rslt = false;
        for(int k=0;k<ptr->K;k++) {
            if( ptr->c_ali.ptr[k].w > 0 )
                rslt = true;
        }
        return rslt;
    }

    void upload(AliBuffer*ptr,cudaStream_t&strm) {
        GPU::upload_async(ptr->g_stk.ptr,ptr->c_stk.ptr,N*N*max_K,strm);
        GPU::upload_async(ptr->g_pad.ptr,ptr->c_pad.ptr,max_K    ,strm);
        GPU::upload_async(ptr->g_ali.ptr,ptr->c_ali.ptr,max_K    ,strm);
        GPU::upload_async(ptr->g_def.ptr,ptr->c_def.ptr,max_K    ,strm);
        if( p_info->local_cc > 0 )
            GPU::upload_async(ptr->g_lcc.ptr,ptr->c_lcc.ptr,N*N*max_K,strm);
    }

};

class AliPool : public PoolCoordinator {

public:
    AliRdrWorker  *workers;
    ArgsAli::Info *p_info;
    WorkerCommand w_cmd;
    RefMap        *p_refs;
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

    AliStats *p_stats;     /// 2D statistics, NULL when disabled
    uint8    *ptcls_base;  /// p_raw of this node's particle list (offsets of the per-tomogram subsets)

    void set_stats(AliStats*stats,uint8*base) {
        p_stats    = stats;
        ptcls_base = base;
    }

    AliPool(ArgsAli::Info*info,References*in_p_refs,int in_max_K,int num_ptcls,StackReader&stkrdr,int in_num_threads)
     : PoolCoordinator(stkrdr,in_num_threads),
       w_cmd(2*in_num_threads+1),
       progress("    Aligning particles",num_ptcls)
    {
        workers  = new AliRdrWorker[in_num_threads];
        p_info   = info;
        p_stats    = NULL;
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

        if( info->norm_type == LOCAL_NORM || info->local_cc > 0 )
            print_local_radii(local_radii);
    }

    ~AliPool() {
        delete [] p_refs;
        delete [] workers;
    }

protected:
    void load_references(References*in_p_refs) {
        R = in_p_refs->num_refs;
        p_refs = new RefMap[R];
        for(int r=0;r<R;r++) {
            p_refs[r].load(in_p_refs->at(r));
            if( p_info->norm_type == LOCAL_NORM || p_info->local_cc > 0 )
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
    /// reference map (and, when aligning against independent halves, to both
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
            if( p_info->norm_type == LOCAL_NORM || p_info->local_cc > 0 )
                local_radii.push_back( p_refs[r].local_radius() );

            if( p_refs[r].has_ref_mask() ) {

                if( p_refs[r].has_ref_map() )
                    spectral_weight_volume(p_refs[r].map,p_refs[r].mask,p_refs[r].numel,
                                           p_refs[r].pix_size,r,g_real,g_fourier,fft3,ifft3,
                                           radial,stream,blk,grd_r,grd_c);

                /// In independent-halves mode the per-orientation projections
                /// are taken from half_A/half_B, so they must receive the same
                /// CFSC spectral weighting as the full map.
                if( p_info->ali_halves && p_refs[r].has_half_maps() ) {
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
        for(int i=0;i<p_info->n_threads;i++) {
            workers[i].ptcl_offset = offset;
            workers[i].setup_working_data(stack,proj_stats,&ptcls,&tomo);
        }
        if( p_info->type == 3 )
            w_cmd.send_command(AliCmd::ALI_3D);
        if( p_info->type == 2 )
            w_cmd.send_command(AliCmd::ALI_2D);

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

#endif /// ALIGNER_H


