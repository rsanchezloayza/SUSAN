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

#ifndef REC_ACC_H
#define REC_ACC_H

#include "datatypes.h"
#include "particles.h"
#include "tomogram.h"
#include "stack_reader.h"
#include "gpu.h"
#include "gpu_fft.h"
#include "gpu_rand.h"
#include "gpu_kernel.h"
#include "gpu_kernel_ctf.h"
#include "gpu_kernel_vol.h"
#include "substack_crop.h"
#include "mrc.h"
#include "io.h"
#include "points_provider.h"
#include "angles_symmetry.h"
#include "reconstruct_args.h"
#include <iostream>

class RecSubstack {
public:
    int N;
    int M;
    int P;
    int maxK;
    int NP;
    int MP;

    GPU::GArrSingle    ss_padded;
    GPU::GArrSingle3   ss_vec_r;
    GPU::GArrSingle2   ss_fourier;
    GPU::GTex2DSingle2 ss_tex;
    GPU::GTex2DSingle  ss_ctf;

    GpuFFT::FFT2D       fft2;
    GpuRand::BoxMullerRand rand;

    RecSubstack(int m,int n,int k,int p,GPU::Stream&stream) : rand(n+p,n+p,k) {
        N  = n;
        M  = m;
        P  = p;
        NP = n+p;
        MP = (NP/2)+1;
        maxK = k;

        ss_padded.alloc(NP*NP*maxK);
        ss_fourier.alloc(MP*NP*maxK);

        ss_vec_r.alloc(MP*NP);

        ss_tex.alloc(MP,NP,maxK);
        ss_ctf.alloc(MP,NP,maxK);

        int3 ss_siz = make_int3(MP,NP,1);
        dim3 blk2D = GPU::get_block_size_2D();
        dim3 grd2D = GPU::calc_grid_size(blk2D,ss_siz.x,ss_siz.y,ss_siz.z);
        GpuKernelsCtf::create_vec_r<<<grd2D,blk2D>>>(ss_vec_r.ptr,ss_siz);

        fft2.alloc(MP,NP,maxK);
        fft2.set_stream(stream.strm);
    }

    void pad_zero(GPU::Stream&stream) {
        ss_padded.clear(stream.strm);
    }

    void pad_normal(GPU::GArrSingle2&g_avg_std,int k,GPU::Stream&stream) {
        int3 ss_pad = make_int3(NP,NP,k);
        rand.gen_normal(ss_padded.ptr,g_avg_std.ptr,ss_pad,stream.strm);
    }

    void add_data(GPU::GArrSingle&g_data,GPU::GArrProj2D&g_ali,int k,GPU::Stream&stream) {
        int3 pad = make_int3(P/2,P/2,0);
        int3 ss_raw = make_int3(N,N,k);
        int3 ss_pad = make_int3(NP,NP,k);
        int3 ss_fou = make_int3(MP,NP,k);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd_raw = GPU::calc_grid_size(blk,N,N,k);
        dim3 grd_pad = GPU::calc_grid_size(blk,NP,NP,k);
        dim3 grd_fou = GPU::calc_grid_size(blk,MP,NP,k);
        GpuKernels::load_pad<<<grd_raw,blk,0,stream.strm>>>(ss_padded.ptr,g_data.ptr,pad,ss_raw,ss_pad);
        GpuKernels::fftshift2D<<<grd_pad,blk,0,stream.strm>>>(ss_padded.ptr,ss_pad);
        fft2.exec(ss_fourier.ptr,ss_padded.ptr);
        GpuKernels::sampling_correction_2D<<<grd_fou,blk,0,stream.strm>>>(ss_fourier.ptr,2.0,ss_fou);
        GpuKernels::fftshift2D<<<grd_fou,blk,0,stream.strm>>>(ss_fourier.ptr,ss_fou);
        GpuKernels::subpixel_shift<<<grd_fou,blk,0,stream.strm>>>(ss_fourier.ptr,g_ali.ptr,ss_fou);
    }

    void set_no_ctf(GPU::GArrDefocus&g_def,float3 bandpass,int k,GPU::Stream&stream,bool use_max_res=true) {
        int3 ss = make_int3(MP,NP,k);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd = GPU::calc_grid_size(blk,MP,NP,k);
        GpuKernelsCtf::ctf_stk_no_correction<<<grd,blk,0,stream.strm>>>(ss_tex.surface,ss_ctf.surface,ss_fourier.ptr,g_def.ptr,bandpass,ss,use_max_res);
    }

    void set_phase_flip(const CtfConst ctf_const,GPU::GArrDefocus&g_def,float3 bandpass,int k,GPU::Stream&stream,bool use_max_res=true) {
        int3 ss = make_int3(MP,NP,k);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd = GPU::calc_grid_size(blk,MP,NP,k);
        GpuKernelsCtf::ctf_stk_phase_flip<<<grd,blk,0,stream.strm>>>(ss_tex.surface,ss_ctf.surface,ss_fourier.ptr,ctf_const,g_def.ptr,bandpass,ss,use_max_res);
    }

    void set_wiener(const CtfConst ctf_const,GPU::GArrDefocus&g_def,float3 bandpass,int k,GPU::Stream&stream,bool use_max_res=true) {
        int3 ss = make_int3(MP,NP,k);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd = GPU::calc_grid_size(blk,MP,NP,k);
        GpuKernelsCtf::ctf_stk_wiener<<<grd,blk,0,stream.strm>>>(ss_tex.surface,ss_ctf.surface,ss_fourier.ptr,ctf_const,g_def.ptr,bandpass,ss,use_max_res);
    }

    void set_pre_wiener(const CtfConst ctf_const,GPU::GArrDefocus&g_def,float3 bandpass,int k,GPU::Stream&stream,bool use_max_res=true) {
        int3 ss = make_int3(MP,NP,k);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd = GPU::calc_grid_size(blk,MP,NP,k);
        GpuKernelsCtf::ctf_stk_pre_wiener<<<grd,blk,0,stream.strm>>>(ss_tex.surface,ss_ctf.surface,ss_fourier.ptr,ctf_const,g_def.ptr,bandpass,ss,use_max_res);
    }

    void set_wiener_ssnr(const CtfConst ctf_const,GPU::GArrDefocus&g_def,float3 bandpass,float2 ssnr,int k,GPU::Stream&stream,bool use_max_res=true) {
        // float2  ssnr; /// x=F; y=S;
        single ssnr_f = -100*ssnr.x;
        single ssnr_s = pow(10,3*ssnr.y);
        int3 ss = make_int3(MP,NP,k);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd = GPU::calc_grid_size(blk,MP,NP,k);
        GpuKernelsCtf::ctf_stk_wiener_ssnr<<<grd,blk,0,stream.strm>>>(ss_tex.surface,ss_ctf.surface,ss_fourier.ptr,ctf_const,g_def.ptr,ssnr_f,ssnr_s,bandpass,ss,use_max_res);
    }

};

/// Real-space weighted back-projection of a substack: crops of N padded to NP, filtered in Fourier space
/// (bandpass, CTF sign, radial weight, KB prefilter), back to real space and back-projected into a B^3 box.
class RecWbp {
public:
    int N;
    int P;
    int NP;
    int MP;
    int maxK;

    GPU::GArrSingle    ss_padded;
    GPU::GArrSingle    ss_msk_pad;
    GPU::GArrSingle2   ss_fourier;
    GPU::GTex2DSingle  ss_tex;
    GPU::GTex2DSingle  ss_msk;

    GpuFFT::FFT2D       fft2;
    GpuFFT::IFFT2D      ifft2;
    GpuRand::BoxMullerRand rand;

    float3 kb;

    RecWbp(int n,int k,int p,GPU::Stream&stream) : rand(n+p,n+p,k) {
        N  = n;
        P  = p;
        NP = n+p;
        MP = (NP/2)+1;
        maxK = k;

        ss_padded.alloc(NP*NP*maxK);
        ss_msk_pad.alloc(NP*NP*maxK);
        ss_fourier.alloc(MP*NP*maxK);
        ss_tex.alloc(NP,NP,maxK);
        ss_msk.alloc(NP,NP,maxK);

        fft2.alloc(MP,NP,maxK);
        fft2.set_stream(stream.strm);
        ifft2.alloc(MP,NP,maxK);
        ifft2.set_stream(stream.strm);

        kb.x = fmaxf(GpuKernelsVol::kb_krn_host(0.0f),0.0f);
        kb.y = fmaxf(GpuKernelsVol::kb_krn_host(0.5f),0.0f);
        kb.z = fmaxf(GpuKernelsVol::kb_krn_host(1.0f),0.0f);
    }

    /// Pads (zero: with the crop mean, no step at the crop edge for the ramp), moves the crop centre
    /// (N/2 + subpixel t) to the origin, to Fourier space with centred y.
    void add_data(GPU::GArrSingle&g_data,GPU::GArrSingle2&g_pad,GPU::GArrProj2D&g_ali,int pad_type,int k,GPU::Stream&stream) {
        int3 pad    = make_int3(P/2,P/2,0);
        int3 ss_raw = make_int3(N,N,k);
        int3 ss_pad = make_int3(NP,NP,k);
        int3 ss_fou = make_int3(MP,NP,k);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd_raw = GPU::calc_grid_size(blk,N,N,k);
        dim3 grd_pad = GPU::calc_grid_size(blk,NP,NP,k);
        dim3 grd_fou = GPU::calc_grid_size(blk,MP,NP,k);
        if( pad_type == PAD_GAUSSIAN )
            rand.gen_normal(ss_padded.ptr,g_pad.ptr,ss_pad,stream.strm);
        else
            GpuKernels::fill_layer_mean<<<grd_pad,blk,0,stream.strm>>>(ss_padded.ptr,g_pad.ptr,ss_pad);
        GpuKernels::load_pad<<<grd_raw,blk,0,stream.strm>>>(ss_padded.ptr,g_data.ptr,pad,ss_raw,ss_pad);
        GpuKernels::fftshift2D<<<grd_pad,blk,0,stream.strm>>>(ss_padded.ptr,ss_pad);
        fft2.exec(ss_fourier.ptr,ss_padded.ptr);
        GpuKernels::fftshift2D<<<grd_fou,blk,0,stream.strm>>>(ss_fourier.ptr,ss_fou);
        GpuKernels::subpixel_shift<<<grd_fou,blk,0,stream.strm>>>(ss_fourier.ptr,g_ali.ptr,ss_fou);
    }

    void filter(const CtfConst ctf_const,GPU::GArrDefocus&g_def,GPU::GArrSingle2&g_axis,float3 bandpass,
                int rad_type,float3 rad,float2 sirt,bool flip,int k,GPU::Stream&stream) {
        int3 ss = make_int3(MP,NP,k);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd = GPU::calc_grid_size(blk,MP,NP,k);
        GpuKernelsCtf::wbp_filter<<<grd,blk,0,stream.strm>>>(ss_fourier.ptr,ctf_const,g_def.ptr,g_axis.ptr,bandpass,rad_type,rad,sirt,kb,flip,ss);
    }

    /// Valid mask of the crops (1 valid, 0 outside the frame or on the fill), 0 in the padding.
    void add_mask(GPU::GArrSingle&g_msk,int k,GPU::Stream&stream) {
        int3 pad    = make_int3(P/2,P/2,0);
        int3 ss_raw = make_int3(N,N,k);
        int3 ss_pad = make_int3(NP,NP,k);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd_raw = GPU::calc_grid_size(blk,N,N,k);
        dim3 grd_pad = GPU::calc_grid_size(blk,NP,NP,k);
        ss_msk_pad.clear(stream.strm);
        GpuKernels::load_pad<<<grd_raw,blk,0,stream.strm>>>(ss_msk_pad.ptr,g_msk.ptr,pad,ss_raw,ss_pad);
        GpuKernels::load_surf<<<grd_pad,blk,0,stream.strm>>>(ss_msk.surface,ss_msk_pad.ptr,ss_pad);
    }

    /// Back to real space (centre at NP/2) into the layered texture.
    void to_texture(int k,GPU::Stream&stream) {
        int3 ss_pad = make_int3(NP,NP,k);
        int3 ss_fou = make_int3(MP,NP,k);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd_pad = GPU::calc_grid_size(blk,NP,NP,k);
        dim3 grd_fou = GPU::calc_grid_size(blk,MP,NP,k);
        GpuKernels::fftshift2D<<<grd_fou,blk,0,stream.strm>>>(ss_fourier.ptr,ss_fou);
        ifft2.exec(ss_padded.ptr,ss_fourier.ptr);
        GpuKernels::fftshift2D<<<grd_pad,blk,0,stream.strm>>>(ss_padded.ptr,ss_pad);
        GpuKernels::load_surf<<<grd_pad,blk,0,stream.strm>>>(ss_tex.surface,ss_padded.ptr,ss_pad);
    }

    void backproject(GPU::GArrSingle&p_vol,GPU::GArrProj2D&g_ali,int B,int k,GPU::Stream&stream) {
        long n = (long)B*B*B*WBP_LANES;
        dim3 blk(256,1,1);
        dim3 grd((unsigned int)((n+255)/256),1,1);
        GpuKernelsVol::wbp_backproject<WBP_LANES><<<grd,blk,0,stream.strm>>>(p_vol.ptr,g_ali.ptr,ss_tex.texture,ss_msk.texture,B,NP,k);
    }
};

class RecAcc {

public:
    int maxK;
    int NP;
    int MP;

    dim3 blk;
    dim3 grd_2D;
    dim3 grd_3D;

    GPU::GArrDouble2 vol_acc;
    GPU::GArrDouble  vol_wgt;

    /// Per-source-pixel splat geometry, filled by splat_prepass and read by the main kernel:
    /// xyz is the landing point, w is sigma_t (which also sets the support radius); splat_norm
    /// is (1/normalizer, cull exponent), with 1/normalizer 0 to skip the pixel.
    GPU::GArrSingle4 splat_geom;
    GPU::GArrSingle2 splat_norm;
    dim3 blk_splat;
    dim3 grd_splat;

    void alloc(const int x,const int y,const int z,const bool with_splat=true) {
        MP = x;
        NP = y;
        maxK = z;

        vol_acc.alloc(MP*NP*NP);
        vol_wgt.alloc(MP*NP*NP);

        vol_acc.clear();
        vol_wgt.clear();

        blk = GPU::get_block_size_2D();
        grd_2D = GPU::calc_grid_size(blk,MP,NP,maxK);
        grd_3D = GPU::calc_grid_size(blk,MP,NP,NP);

        if( with_splat ) {
            splat_geom.alloc(MP*NP*maxK);
            splat_norm.alloc(MP*NP*maxK);
        }

        /// One warp per source pixel: x is the lane, y indexes the warps in the block.
        blk_splat = dim3(SUSAN_CUDA_WARP,SPLAT_WARPS,1);
        grd_splat = dim3((unsigned int)GPU::div_round_up(MP,SPLAT_WARPS),NP,maxK);

    }

    void clear() {
        vol_acc.clear();
        vol_wgt.clear();
    }

    void insert_linear_fwd(GPU::GTex2DSingle2&ss_stk,GPU::GTex2DSingle&ss_wgt,GPU::GArrProj2D&g_ali,float3 bandpass,int k,GPU::Stream&stream) {
        /// insert_stk_atomic faster for larger volumes (small bottleneck, less operations).
        GpuKernelsVol::insert_stk_atomic<<<grd_2D,blk,0,stream.strm>>>(vol_acc.ptr,vol_wgt.ptr,ss_stk.texture,ss_wgt.texture,g_ali.ptr,bandpass,MP,NP,k);
    }

    void insert_kaiser_bessel_fwd(GPU::GTex2DSingle2&ss_stk,GPU::GTex2DSingle&ss_wgt,GPU::GArrProj2D&g_ali,float3 bandpass,int k,GPU::Stream&stream) {
        /// insert_stk_atomic faster for larger volumes (small bottleneck, less operations).
        GpuKernelsVol::insert_stk_kb_atomic<<<grd_2D,blk,0,stream.strm>>>(vol_acc.ptr,vol_wgt.ptr,ss_stk.texture,ss_wgt.texture,g_ali.ptr,bandpass,MP,NP,k);
    }

    void insert_splat_fwd(GPU::GTex2DSingle2&ss_stk,GPU::GTex2DSingle&ss_wgt,GPU::GArrProj2D&g_ali,GPU::GArrDefocus&g_def,float splat_gain,float3 bandpass,int k,GPU::Stream&stream) {
        /// bandpass is not applied as a weight here; it only sets the kernel width, together
        /// with the per-projection max_res (see splat_prepass).
        GpuKernelsVol::splat_prepass<<<grd_2D,blk,0,stream.strm>>>(splat_geom.ptr,splat_norm.ptr,g_ali.ptr,g_def.ptr,splat_gain,bandpass,MP,NP,k);
        GpuKernelsVol::insert_stk_splat_atomic<<<grd_splat,blk_splat,0,stream.strm>>>(vol_acc.ptr,vol_wgt.ptr,ss_stk.texture,ss_wgt.texture,splat_geom.ptr,splat_norm.ptr,g_ali.ptr,MP,NP,k);
    }

    void insert_linear_bwd(GPU::GTex2DSingle2&ss_stk,GPU::GTex2DSingle&ss_wgt,GPU::GArrProj2D&g_ali,float3 bandpass,int k,GPU::Stream&stream) {
        /// insert_stk faster for small volumes (no bottleneck, more operations).
        GpuKernelsVol::insert_stk<<<grd_3D,blk,0,stream.strm>>>(vol_acc.ptr,vol_wgt.ptr,ss_stk.texture,ss_wgt.texture,g_ali.ptr,bandpass,MP,NP,k);
    }

    void fftshift_wgt(GPU::Stream&stream) {
        GpuKernels::fftshift3D<<<grd_3D,blk,0,stream.strm>>>(vol_wgt.ptr,MP,NP);
    }
};

class RecInvWgt {
public:
    int N;
    int M;

    int3 siz;
    dim3 blk;
    dim3 grd;

    int   inv_iter;
    float inv_gstd;

    int n_krnl;
    GPU::GArrDouble  g_wgt;
    GPU::GArrDouble  g_tmp;
    GPU::GArrDouble  g_conv;
    GPU::GArrSingle4 g_krnl;

    RecInvWgt(int n,int m,int in_iter,float in_gstd) {
        N = n;
        M = m;
        siz = make_int3(M,N,N);
        blk = GPU::get_block_size_2D();
        grd = GPU::calc_grid_size(blk,M,N,N);

        n_krnl   = 0;
        inv_iter = in_iter;
        inv_gstd = in_gstd;

        create_kernel();
        alloc();
    }

    void invert(GPU::GArrDouble&vol_wgt,int lambda_type=INV_PHASE_FLIP,float s=0,float f=0) {

        if( lambda_type == INV_WIENER_ARCTAN ) {
            GpuKernelsVol::invert_wgt_arctan<<<grd,blk>>>(vol_wgt.ptr,s,f,siz);
        }
        else if( lambda_type == INV_WIENER_LOGISTIC ) {
            GpuKernelsVol::invert_wgt_logistic<<<grd,blk>>>(vol_wgt.ptr,s,f,siz);
        }
        else if( inv_iter > 0 ) {
            /// gWgt = gVolWgt;
            /// gVolWgt = sphere(N/2,N);
            /// for ...
            ///    pTemp   = gVolWgt.*pWgt;
            ///    pConv   = convn(pTemp,pKernel);
            ///    gVolWgt = gVolWgt./max( abs(pConv), 0.0000001 );
            GpuKernelsVol::inv_wgt_ite_hard_shrink<<<grd,blk>>>(vol_wgt.ptr,1e-6,siz);
            cudaMemcpy( (void*)g_wgt.ptr, (const void*)(vol_wgt.ptr), sizeof(double)*N*N*M, cudaMemcpyDeviceToDevice);
            GpuKernelsVol::inv_wgt_ite_sphere<<<grd,blk>>>(vol_wgt.ptr,siz);
            for(int i=0;i<inv_iter;i++) {
                GpuKernelsVol::inv_wgt_ite_multiply<<<grd,blk>>>(g_tmp.ptr  , vol_wgt.ptr, g_wgt.ptr , siz);
                GpuKernelsVol::inv_wgt_ite_convolve<<<grd,blk>>>(g_conv.ptr , g_tmp.ptr  , g_krnl.ptr, n_krnl, siz);
                GpuKernelsVol::inv_wgt_ite_divide  <<<grd,blk>>>(vol_wgt.ptr, g_conv.ptr , siz);
            }
        }
        else
            GpuKernelsVol::invert_wgt<<<grd,blk>>>(vol_wgt.ptr,siz);
    }

protected:
    void create_kernel() {
        if( inv_iter > 0 ) {
            float work_std = 2*inv_gstd*inv_gstd;
            float acc = 0;
            uint32 tmp;
            Vec3*c_filt = PointsProvider::sphere(tmp,2,1);
            n_krnl = tmp;
            float4 *c_krnl = new float4[n_krnl];
            for(int i=0;i<n_krnl;i++) {
                c_krnl[i].x = c_filt[i].x;
                c_krnl[i].y = c_filt[i].y;
                c_krnl[i].z = c_filt[i].z;
                c_krnl[i].w = c_krnl[i].x*c_krnl[i].x + c_krnl[i].y*c_krnl[i].y + c_krnl[i].z*c_krnl[i].z;
                c_krnl[i].w = exp(-c_krnl[i].w/work_std);
                acc += c_krnl[i].w;
            }
            for(int i=0;i<n_krnl;i++) {
                c_krnl[i].w = c_krnl[i].w/acc;
            }
            g_krnl.alloc(n_krnl);
            cudaMemcpy( (void*)g_krnl.ptr, (const void*)(c_krnl), sizeof(float4)*n_krnl, cudaMemcpyHostToDevice);
            delete [] c_krnl;
            delete [] c_filt;
        }
    }

    void alloc() {
        if( inv_iter > 0 ) {
            g_wgt.alloc(N*N*M);
            g_tmp.alloc(N*N*M);
            g_conv.alloc(N*N*M);
        }
    }
};

class RecInvVol {
public:
    GPU::GArrSingle2 vol_fou;
    GPU::GArrSingle  vol_pad;
    GpuFFT::IFFT3D ifft3;

    int NP;
    int MP;
    int N;

    RecInvVol(int n,int p) {
        N  = n;
        NP = n+p;
        MP = (NP/2) + 1;
        vol_fou.alloc(NP*NP*MP);
        vol_pad.alloc(NP*NP*NP);
        ifft3.alloc(NP);
    }

    void apply_inv_wgt(GPU::GArrDouble2&vol_acc,GPU::GArrDouble&vol_wgt) {
        int3 siz = make_int3(MP,NP,NP);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd = GPU::calc_grid_size(blk,MP,NP,NP);
        GpuKernels::multiply<<<grd,blk>>>(vol_fou.ptr,vol_acc.ptr,vol_wgt.ptr,siz,1.0/(double)(NP*NP*NP));
    }

    void boost_low_freq(float scale,float value,float decay) {
        int3 siz = make_int3(MP,NP,NP);
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd = GPU::calc_grid_size(blk,MP,NP,NP);
        GpuKernelsVol::boost_low_freq<<<grd,blk>>>(vol_fou.ptr,scale,value,decay,siz);
    }

    void invert_and_extract(GPU::GArrSingle&vol_out,int grid_type=GRIDDING_LINEAR_FWD) {
        dim3 blk = GPU::get_block_size_2D();
        dim3 grd = GPU::calc_grid_size(blk,MP,NP,NP);
        GpuKernels::fftshift3D<<<grd,blk>>>(vol_fou.ptr,MP,NP);
        GpuKernels::sampling_correction_3D<<<grd,blk>>>(vol_fou.ptr,0.5,MP,NP);
        ifft3.exec(vol_pad.ptr,vol_fou.ptr);
        GpuKernels::fftshift3D<<<grd,blk>>>(vol_pad.ptr,NP);

        if(grid_type == GRIDDING_LINEAR_FWD) {
            dim3 grdP = GPU::calc_grid_size(blk,NP,NP,NP);
            GpuKernelsVol::grid_correct_linear<<<grdP,blk>>>(vol_pad.ptr,NP);
        }
        else
        if(grid_type == GRIDDING_KAISER_BESSEL_FWD) {
            dim3 grdP = GPU::calc_grid_size(blk,NP,NP,NP);
            GpuKernelsVol::grid_correct_kb<<<grdP,blk>>>(vol_pad.ptr,NP);
        }

        int3 siz_raw = make_int3(N,N,N);
        int3 siz_pad = make_int3(NP,NP,NP);
        dim3 grd3 = GPU::calc_grid_size(blk,N,N,N);
        GpuKernels::remove_pad_vol<<<grd3,blk>>>(vol_out.ptr,vol_pad.ptr,(NP-N)/2,siz_raw,siz_pad);
    }
};

class RecSym {

public:
    int N;
    int M;

    std::vector<M33f> angs;

    int3 siz;
    dim3 blk;
    dim3 grd;

    GPU::GArrDouble2 t_val;
    GPU::GArrDouble  t_wgt;

    RecSym(const int x,const int y,const char*symmetry) {
        M = x;
        N = y;

        angs = AnglesSymmetry::get_rotation_list(symmetry);

        siz = make_int3(M,N,N);
        blk = GPU::get_block_size_2D();
        grd = GPU::calc_grid_size(blk,M,N,N);

        if( angs.size() > 1 ) {
            t_val.alloc(M*N*N);
            t_wgt.alloc(M*N*N);
        }
    }

    ~RecSym() {
    }

    void apply_sym(GPU::GArrDouble2&vol_acc,GPU::GArrDouble&vol_wgt) {
        if( angs.size() > 1 ) {
            cudaMemcpy(t_val.ptr,vol_acc.ptr,sizeof(double2)*M*N*N,cudaMemcpyDeviceToDevice);
            cudaMemcpy(t_wgt.ptr,vol_wgt.ptr,sizeof(double )*M*N*N,cudaMemcpyDeviceToDevice);

            GPU::sync();

            Rot33 Rsym;
            for(uint32 i=1;i<angs.size();i++) {
                Math::set(Rsym,angs[i]);
                //V3f tmp;
                //Math::Rmat_eZYZ(tmp,p_angs[i]);
                //printf("%3d: %f %f %f\n",i,tmp(0)*RAD2DEG,tmp(1)*RAD2DEG,tmp(2)*RAD2DEG);
                GpuKernelsVol::add_symmetry<<<grd,blk>>>(vol_acc.ptr,vol_wgt.ptr,t_val.ptr,t_wgt.ptr,Rsym,M,N);
                GPU::sync();
            }
        }

    }
};


#endif /// REC_ACC_H


