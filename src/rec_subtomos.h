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

#ifndef REC_SUBTOMO_H
#define REC_SUBTOMO_H

#include <iostream>
#include "datatypes.h"
#include "thread_sharing.h"
#include "thread_base.h"
#include "pool_coordinator.h"
#include "particles.h"
#include "tomogram.h"
#include "stack_reader.h"
#include "gpu.h"
#include "gpu_kernel.h"
#include "gpu_kernel_ctf.h"
#include "substack_crop.h"
#include "mrc.h"
#include "em.h"
#include "io.h"
#include "points_provider.h"
#include "rec_acc.h"
#include "progress.h"
#include "rec_subtomos_args.h"

typedef enum {
    REC_EXEC=1
} RecCmd;

class RecBuffer {

public:
    GPU::GHostSingle  c_stk;
    GPU::GHostFloat2  c_pad;
    GPU::GHostProj2D  c_ali;
    GPU::GHostDefocus c_def;
    GPU::GHostFloat2  c_axis;
    GPU::GHostSingle  c_msk;
    GPU::GArrSingle   g_stk;
    GPU::GArrSingle   g_msk;
    GPU::GArrSingle2  g_pad;
    GPU::GArrProj2D   g_ali;
    GPU::GArrDefocus  g_def;
    GPU::GArrSingle2  g_axis;
    Particle ptcl;
    CtfConst ctf_vals;
    float    angle_step;
    float    w_total;
    int      K;

    RecBuffer(int N,int max_k) {
        c_stk.alloc(N*N*max_k);
        g_stk.alloc(N*N*max_k);
        c_pad.alloc(max_k);
        g_pad.alloc(max_k);
        c_ali.alloc(max_k);
        g_ali.alloc(max_k);
        c_def.alloc(max_k);
        g_def.alloc(max_k);
        c_axis.alloc(max_k);
        g_axis.alloc(max_k);
    }

    void alloc_mask(int N,int max_k) {
        c_msk.alloc(N*N*max_k);
        g_msk.alloc(N*N*max_k);
    }

    ~RecBuffer() {
    }

};

class RecSubtomoWorker : public Worker {

public:
    ArgsRecSubtomo::Info *p_info;
    float                *p_stack;
    ParticlesSubset      *p_ptcls;
    Tomogram             *p_tomo;
    int gpu_ix;
    int max_K;
    int N;
    int B;
    int M;
    int P;
    int pad_type;
    int ctf_type;
    float3  bandpass;
    float2  ssnr; /// x=F; y=S;

    int NP;
    int MP;

    int    w_inv_ite;
    float  w_inv_std;
    
    float bp_pad;

    SubstackCrop    ss_cropper;

    char out_file[SUSAN_FILENAME_LENGTH];

    RecSubtomoWorker() {
    }

    ~RecSubtomoWorker() {
    }

    void setup_global_data(int id,int in_max_K,ArgsRecSubtomo::Info*info,WorkerCommand*in_worker_cmd) {
        worker_id  = id;
        worker_cmd = in_worker_cmd;

        p_info   = info;
        int threads_per_gpu = (info->n_threads)/(info->n_gpu);
        gpu_ix   = info->p_gpu[ id / threads_per_gpu ];
        max_K    = in_max_K;
        pad_type = info->pad_type;


        B = info->box_size;
        N = B + 2*info->halo;
        M = (N/2)+1;
        P = info->pad_size;

        ss_cropper.init(N,info->norm_type,pad_type);
        ss_cropper.partial = (info->rec_mode == REC_WBP);

        NP = N + P;
        MP = (NP/2)+1;

        ctf_type = info->ctf_type;

        float bp_scale = ((float)NP)/((float)B);
        bp_pad = bp_scale*info->fpix_roll/2;
        bandpass.x = max(bp_scale*info->fpix_min-bp_pad,0.0);
        bandpass.y = min(bp_scale*info->fpix_max+bp_pad,(float)NP/2);
        bandpass.z = bp_scale*sqrt(info->fpix_roll);
        ssnr.x     = info->ssnr_F;
        ssnr.y     = info->ssnr_S;
        w_inv_ite  = info->w_inv_ite;
        w_inv_std  = info->w_inv_std;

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
        RecBuffer buffer(N,max_K);

        if( p_info->rec_mode == REC_WBP ) {
            main_wbp(buffer,stream);
            return;
        }

        RecSubstack ss_data(M,N,max_K,P,stream);
        RecInvWgt inv_wgt(NP,MP,w_inv_ite,w_inv_std);
        RecInvVol inv_vol(N,P);
        RecAcc vol;
        vol.alloc(MP,NP,max_K,false);

        GPU::GArrSingle p_vol;
        p_vol.alloc(N*N*N);

        float*map = new float[N*N*N];

        int current_cmd;

        while( (current_cmd = worker_cmd->read_command()) >= 0 ) {
            switch(current_cmd) {
                case REC_EXEC:
                    crop_loop(map,p_vol,inv_wgt,inv_vol,ss_data,vol,buffer,stream);
                    break;
                default:
                    break;
            }
        }

        delete [] map;
    }

    void main_wbp(RecBuffer&buffer,GPU::Stream&stream) {
        GpuKernelsVol::init_kb_lut();
        buffer.alloc_mask(N,max_K);
        RecWbp wbp(N,max_K,P,stream);
        GPU::GArrSingle p_vol;
        p_vol.alloc(B*B*B);
        float*map = new float[B*B*B];

        int current_cmd;
        while( (current_cmd = worker_cmd->read_command()) >= 0 ) {
            if( current_cmd == REC_EXEC )
                wbp_loop(map,p_vol,wbp,buffer,stream);
        }

        delete [] map;
    }

    void wbp_loop(float*map,GPU::GArrSingle&p_vol,RecWbp&wbp,RecBuffer&buffer,GPU::Stream&stream) {
        for(int i=worker_id;i<p_ptcls->n_ptcl;i+=p_info->n_threads) {
            p_ptcls->get(buffer.ptcl,i);
            read_defocus(buffer);
            crop_substack(buffer);
            work_progress++;
            work_accumul++;
            if( check_substack(buffer) ) {
                upload(buffer,stream.strm);
                GPU::upload_async(buffer.g_axis.ptr,buffer.c_axis.ptr,max_K,stream.strm);
                GPU::upload_async(buffer.g_msk.ptr,buffer.c_msk.ptr,N*N*max_K,stream.strm);
                /// Exact slope for the weighted average: W*dtheta per cycle/px; clipped at the box Crowther frequency 1/(B*dtheta),
                /// or at radial_lim Fourier pixels of the box.  SIRT-like: sirt_iter, and B to the box Fourier pixels.
                float  r_lim = (p_info->radial_lim > 0) ? buffer.w_total*buffer.angle_step*p_info->radial_lim/B : buffer.w_total/B;
                float3 rad   = make_float3(buffer.w_total*buffer.angle_step/NP,r_lim,1.0f/buffer.w_total);
                float2 sirt  = make_float2((float)p_info->sirt_iter,(float)B);
                wbp.add_data(buffer.g_stk,buffer.g_pad,buffer.g_ali,pad_type,buffer.K,stream);
                wbp.filter(buffer.ctf_vals,buffer.g_def,buffer.g_axis,bandpass,p_info->radial_wgt,rad,sirt,ctf_type==INV_PHASE_FLIP,buffer.K,stream);
                wbp.to_texture(buffer.K,stream);
                wbp.add_mask(buffer.g_msk,buffer.K,stream);
                wbp.backproject(p_vol,buffer.g_ali,B,buffer.K,stream);
                GPU::download_async(map,p_vol.ptr,B*B*B,stream.strm);
                stream.sync();
                write_map(map,buffer);
            }
        }
    }

    void write_map(float*map,RecBuffer&buffer) {
        if( p_info->norm_output ) {
            float avg,std;
            Math::get_avg_std(avg,std,map,B*B*B);
            Math::normalize(map,B*B*B,avg,std);
        }
        if( p_info->invert ) {
            Math::mul(map,-1.0f,B*B*B);
        }
        if( p_info->out_fmt == CROP_MRC ) {
            sprintf(out_file,"%s/particle_%06d.mrc",p_info->out_dir,buffer.ptcl.ptcl_id());
            Mrc::write(map,B,B,B,out_file);
        }
        else if( p_info->out_fmt == CROP_EM ) {
            sprintf(out_file,"%s/particle_%06d.em",p_info->out_dir,buffer.ptcl.ptcl_id());
            EM::write(map,B,B,B,out_file);
        }
    }

    /// Central B^3 of the N^3 map, in place.
    void extract_box(float*map) {
        int h = (N-B)/2;
        for(int z=0;z<B;z++)
            for(int y=0;y<B;y++)
                memmove(map+(size_t)B*(y+(size_t)B*z),map+h+(size_t)N*(y+h+(size_t)N*(z+h)),sizeof(float)*B);
    }

    void crop_loop(float*map,GPU::GArrSingle&p_vol,RecInvWgt&inv_wgt,RecInvVol&inv_vol,RecSubstack&ss_data,RecAcc&vol,RecBuffer&buffer,GPU::Stream&stream) {
        for(int i=worker_id;i<p_ptcls->n_ptcl;i+=p_info->n_threads) {
            p_ptcls->get(buffer.ptcl,i);
            read_defocus(buffer);
            crop_substack(buffer);
            work_progress++;
            work_accumul++;
            if( check_substack(buffer) ) {
                vol.clear();
                upload(buffer,stream.strm);
                add_data(ss_data,buffer,stream);
                correct_ctf(ss_data,buffer,stream);
                insert_vol(vol,ss_data,buffer,stream);
                stream.sync();
                reconstruct_core(p_vol,inv_wgt,inv_vol,vol.vol_acc,vol.vol_wgt);
                cudaMemcpy((void*)map,(const void*)p_vol.ptr,sizeof(float)*N*N*N,cudaMemcpyDeviceToHost);
                if( N > B )
                    extract_box(map);
                write_map(map,buffer);

                if( p_info->relion_ctf ) {
                    double*d_wgt = new double[M*N*N];
                    float *f_wgt = new float [M*N*N];
                    vol.clear();
                    ss_data.set_wiener(buffer.ctf_vals,buffer.g_def,bandpass,buffer.K,stream);
                    insert_vol(vol,ss_data,buffer,stream);
                    vol.fftshift_wgt(stream);
                    stream.sync();
                    cudaMemcpy((void*)d_wgt,(const void*)vol.vol_wgt.ptr,sizeof(double)*M*N*N,cudaMemcpyDeviceToHost);
                    for(int i=0;i<(M*N*N);i++) f_wgt[i] = (float)d_wgt[i];
                    sprintf(out_file,"%s/particle_%06d.ctf.mrc",p_info->out_dir,buffer.ptcl.ptcl_id());
                    Mrc::write(f_wgt,M,N,N,out_file);
                }

                stream.sync();
            }
        }
    }

    void read_defocus(RecBuffer&ptr) {
        ptr.K = p_tomo->stk_dim.z;

        float lambda = Math::get_lambda( p_tomo->KV );

        ptr.ctf_vals.AC = p_tomo->AC;
        ptr.ctf_vals.CA = sqrt(1-p_tomo->AC*p_tomo->AC);
        ptr.ctf_vals.apix = p_tomo->pix_size;
        ptr.ctf_vals.LambdaPi = M_PI*lambda;
        ptr.ctf_vals.CsLambda3PiH = lambda*lambda*lambda*(p_tomo->CS*1e7)*M_PI/2;

        memcpy( (void*)(ptr.c_def.ptr), (const void*)(ptr.ptcl.def), sizeof(Defocus)*ptr.K  );

        for(int k=0;k<ptr.K;k++) {
            if( ptr.c_def.ptr[k].max_res > 0 ) {
                ptr.c_def.ptr[k].max_res = ((float)NP)*p_tomo->pix_size/ptr.c_def.ptr[k].max_res;
                ptr.c_def.ptr[k].max_res = min(ptr.c_def.ptr[k].max_res+bp_pad,(float)NP/2);
            }
        }
    }

    void crop_substack(RecBuffer&ptr) {
        V3f pt_space,pt_tomo,pt_stack,pt_crop,pt_subpix,eu_ZYZ;
        M33f R_2D,R_3D,R_base,R_gpu;

        int r = ptr.ptcl.ref_cix();

        calc_R(R_3D,ptr.ptcl.ali_eu[r],p_info->use_ali);

        pt_space = ptr.ptcl.pos3d(r);
        pt_tomo  = p_tomo->to_tomo(pt_space);

        for(int k=0;k<ptr.K;k++) {
            if( ptr.ptcl.prj_w[k] > 0 ) {

                calc_R(R_2D,ptr.ptcl.prj_eu[k],p_info->use_ali);
                R_base = R_2D * p_tomo->R[k];
                ptr.c_axis.ptr[k].x = R_base(0,1);
                ptr.c_axis.ptr[k].y = R_base(1,1);
                if( p_info->rec_mode == REC_WBP ) {
                    M33f S = M33f::Identity();
                    S(0,0) = p_tomo->s[k];
                    S(1,1) = p_tomo->s[k];
                    R_base = R_2D * S * p_tomo->R[k];
                }

                pt_crop = p_tomo->to_stack( p_tomo->project(pt_tomo,k,ptr.ptcl.shift2d(k)) );

                /// Get subpixel shift and setup data for upload to GPU
                ptr.c_ali.ptr[k].t.x = (pt_crop(0) - floor(pt_crop(0)));
                ptr.c_ali.ptr[k].t.y = (pt_crop(1) - floor(pt_crop(1)));
                ptr.c_ali.ptr[k].t.z = 0;
                ptr.c_ali.ptr[k].w = ptr.ptcl.prj_w[k];
                R_gpu = (R_base*R_3D).transpose();
                Math::set( ptr.c_ali.ptr[k].R, R_gpu );

                /// Crop
                if( !ss_cropper.crop(ptr.c_stk.ptr+(k*N*N),ptr.c_pad.ptr[k],p_stack,pt_crop,k,ptr.ptcl.ptcl_id()) )
                    ptr.c_ali.ptr[k].w = 0;
                else if( p_info->rec_mode == REC_WBP ) {
                    memcpy(ptr.c_msk.ptr+(k*N*N),ss_cropper.mask(),sizeof(float)*N*N);
                }
            }
            else {
                ptr.c_ali.ptr[k].w = 0;
            }
        }

        /// W from the particle's weights before any crop is rejected: the WBP DC weight 1/W (and so the
        /// mean level) is the same for every block, whatever part of it lies outside the frame.
        ptr.angle_step = p_tomo->get_tilt_step_rad();
        ptr.w_total = 0;
        for(int k=0;k<ptr.K;k++)
            ptr.w_total += fmaxf(ptr.ptcl.prj_w[k],0.0f);
    }

    bool check_substack(RecBuffer&ptr) {
        bool rslt = false;
        for(int k=0;k<ptr.K;k++) {
            if( ptr.c_ali.ptr[k].w > 0 )
                rslt = true;
        }
        return rslt;
    }

    void upload(RecBuffer&ptr,cudaStream_t&strm) {
        GPU::upload_async(ptr.g_stk.ptr,ptr.c_stk.ptr,N*N*max_K,strm);
        GPU::upload_async(ptr.g_pad.ptr,ptr.c_pad.ptr,max_K    ,strm);
        GPU::upload_async(ptr.g_ali.ptr,ptr.c_ali.ptr,max_K    ,strm);
        GPU::upload_async(ptr.g_def.ptr,ptr.c_def.ptr,max_K    ,strm);
    }

    void add_data(RecSubstack&ss_data,RecBuffer&ptr,GPU::Stream&stream) {
        if( pad_type == PAD_ZERO )
            ss_data.pad_zero(stream);
        if( pad_type == PAD_GAUSSIAN )
            ss_data.pad_normal(ptr.g_pad,ptr.K,stream);

        ss_data.add_data(ptr.g_stk,ptr.g_ali,ptr.K,stream);

    }

    void correct_ctf(RecSubstack&ss_data,RecBuffer&ptr,GPU::Stream&stream) {
        if( ctf_type == INV_NO_INV )
            ss_data.set_no_ctf(ptr.g_def,bandpass,ptr.K,stream);
        if( ctf_type == INV_PHASE_FLIP )
            ss_data.set_phase_flip(ptr.ctf_vals,ptr.g_def,bandpass,ptr.K,stream);
        if( ctf_type == INV_WIENER )
            ss_data.set_wiener(ptr.ctf_vals,ptr.g_def,bandpass,ptr.K,stream);
        if( ctf_type == INV_WIENER_SSNR )
            ss_data.set_wiener_ssnr(ptr.ctf_vals,ptr.g_def,bandpass,ssnr,ptr.K,stream);
        if( ctf_type == INV_PRE_WIENER )
            ss_data.set_pre_wiener(ptr.ctf_vals,ptr.g_def,bandpass,ptr.K,stream);

    }

    void insert_vol(RecAcc&vol,RecSubstack&ss_data,RecBuffer&ptr,GPU::Stream&stream) {
        vol.insert_linear_fwd(ss_data.ss_tex,ss_data.ss_ctf,ptr.g_ali,bandpass,ptr.K,stream);
    }

    void reconstruct_core(GPU::GArrSingle&p_vol,RecInvWgt&inv_wgt,RecInvVol&inv_vol,GPU::GArrDouble2&p_acc,GPU::GArrDouble&p_wgt) {
        float frq_scale = (float)NP/(float)B;
        inv_wgt.invert(p_wgt,ctf_type,ssnr.y*frq_scale,ssnr.x*frq_scale);
        inv_vol.apply_inv_wgt(p_acc,p_wgt);
        if( p_info->boost_low_fq_scale > 0 ) {
            float factor = NP;
            factor = factor/B;
            inv_vol.boost_low_freq(p_info->boost_low_fq_scale,
                                   p_info->boost_low_fq_value*factor,
                                   p_info->boost_low_fq_decay*factor);
        }
        inv_vol.invert_and_extract(p_vol);
    }

    void calc_R(M33f&R_out,const Vec3&eu_in,bool use_ali) {
        V3f eu_ZYZ;

        if( use_ali ) {
            eu_ZYZ(0) = eu_in.x;
            eu_ZYZ(1) = eu_in.y;
            eu_ZYZ(2) = eu_in.z;
        }
        else {
            eu_ZYZ(0) = 0;
            eu_ZYZ(1) = 0;
            eu_ZYZ(2) = 0;
        }
        Math::eZYZ_Rmat(R_out,eu_ZYZ);
    }

};

class RecSubtomoPool : public PoolCoordinator {

public:
    RecSubtomoWorker  *workers;
    ArgsRecSubtomo::Info *p_info;
    WorkerCommand w_cmd;
    int max_K;
    int N;
    int M;
    int P;
    int n_ptcls;
    int NP;
    int MP;

    ProgressReporter progress;

    RecSubtomoPool(ArgsRecSubtomo::Info*info,int in_max_K,int num_ptcls,StackReader&stkrdr,int in_num_threads)
     : PoolCoordinator(stkrdr,in_num_threads), w_cmd(in_num_threads+1), progress("    Creating subtomograms",num_ptcls) {
        workers  = new RecSubtomoWorker[in_num_threads];
        p_info   = info;
        max_K    = in_max_K;
        n_ptcls  = num_ptcls;
        N = info->box_size;
        M = (N/2)+1;
        P = info->pad_size;
        NP = N+P;
        MP = (NP/2)+1;

        IO::create_dir(info->out_dir);
    }

    ~RecSubtomoPool() {
        delete [] workers;
    }

protected:

    void coord_init() {
        for(int i=0;i<p_info->n_threads;i++) {
            workers[i].setup_global_data(i,max_K,p_info,&w_cmd);
            workers[i].start();
        }
        progress_start();
    }

    void coord_main(float*stack,ParticlesSubset&ptcls,Tomogram&tomo) {

        w_cmd.presend_sync();
        for(int i=0;i<p_info->n_threads;i++) {
            workers[i].setup_working_data(stack,proj_stats,&ptcls,&tomo);
        }
        w_cmd.send_command(RecCmd::REC_EXEC);

        show_progress(ptcls.n_ptcl);

        w_cmd.send_command(WorkerCommand::BasicCommands::CMD_IDLE);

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

    void progress_start() {
        progress.start();
    }

    void show_progress(const int ptcls_in_tomo) {
        int cur_progress=0;
        while( (cur_progress=count_progress()) < ptcls_in_tomo ) {
            progress.update(count_accumul(),cur_progress==0);
            sleep(1);
        }
    }

    void show_done() {
        progress.finish();
    }

};

#endif /// REC_SUBTOMO_H


