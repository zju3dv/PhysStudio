// Double precision 3x3 block Jacobi PCG for the reduced shell matrix.
// Replays fixed batches. A device-side flag freezes the converged iterate.
#include <cuda_runtime.h>
#include <stdexcept>
#include <cmath>
#include <vector>
#include <string>

namespace {
void ensure(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
constexpr int B=128;
using V=double3;
__device__ inline double dot(V a,V b) {return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ inline V add(V a,double k,V b) {return {a.x+k*b.x,a.y+k*b.y,a.z+k*b.z};}
struct State {double rho,a,b,tol;int k,done;};
struct Work {
    int n,ld,width;
    State *s;
    double *A,*M;
    int *col;
    V *x,*p,*z,*r,*ap;
    double2 *partial;
};
__device__ V mul(double* a,int row,int stride,V p){
    return {a[row]*p.x+a[row+stride]*p.y+a[row+2*stride]*p.z,
            a[row+3*stride]*p.x+a[row+4*stride]*p.y+a[row+5*stride]*p.z,
            a[row+6*stride]*p.x+a[row+7*stride]*p.y+a[row+8*stride]*p.z};
}
__device__ inline double2 reduce(double2 v){
    __shared__ double2 part[B/32];
    for(int m=16;m;m>>=1){
        v.x+=__shfl_down_sync(0xffffffff,v.x,m);
        v.y+=__shfl_down_sync(0xffffffff,v.y,m);
    }
    if(!(threadIdx.x&31))part[threadIdx.x>>5]=v;
    __syncthreads();
    if(threadIdx.x<B/32)v=part[threadIdx.x];
    else v={};
    if(threadIdx.x<32) for(int m=B/64;m;m>>=1) {
        v.x+=__shfl_down_sync(0xffffffff,v.x,m);
        v.y+=__shfl_down_sync(0xffffffff,v.y,m);
    }
    return v;
}
__global__ void spmv(Work w){
    if(w.s->done)return;
    int i=blockIdx.x*B+threadIdx.x;
    double2 v={};
    if(i<w.n){
        V ap={};
        for(int j=0;j<w.width;j++){
            int col=w.col[j*w.ld+i];
            if(col<0)break;
            ap=add(ap,1.,mul(w.A,9*j*w.ld+i,w.ld,w.p[col]));
        }
        w.ap[i]=ap;
        v.x=dot(w.p[i],ap);
    }
    v=reduce(v);
    if(!threadIdx.x)w.partial[blockIdx.x]=v;
}
template<int stage> __global__ void scalar(Work w){
    if(w.s->done)return;
    double2 v={};
    for(int j=threadIdx.x;j<(w.n+B-1)/B;j+=B){
        v.x+=w.partial[j].x;v.y+=w.partial[j].y;
    }
    v=reduce(v);
    if(!threadIdx.x){
        State& s=*w.s;
        if(!isfinite(v.x)||!isfinite(v.y)){s.done=-1;return;}
        if(stage==0){
            s.rho=v.x;s.tol*=v.y;
            if(v.y==0.)s.done=1;
        }else if(stage==1){
            if(v.x<=0.)s.done=-1;
            else s.a=s.rho/v.x;
        }else{
            ++s.k;
            s.b=v.x/s.rho;
            s.rho=v.x;
            if(v.y<=s.tol)s.done=1;
        }
    }
}
template<bool init> __global__ void update(Work w){
    if(w.s->done)return;
    int i=blockIdx.x*B+threadIdx.x;
    double2 v={};
    if(i<w.n){
        V r=w.r[i];
        if(init)w.x[i]={};
        else{
            w.x[i]=add(w.x[i],-w.s->a,w.p[i]);
            w.r[i]=r=add(r,-w.s->a,w.ap[i]);
        }
        V z=mul(w.M,i,w.ld,r);
        w.z[i]=z;
        if(init)w.p[i]=z;
        v={dot(r,z),dot(r,r)};
    }
    v=reduce(v);
    if(!threadIdx.x)w.partial[blockIdx.x]=v;
}
__global__ void search(Work w){
    if(w.s->done)return;
    int i=blockIdx.x*B+threadIdx.x;
    if(i<w.n)w.p[i]=add(w.z[i],w.s->b,w.p[i]);
}
struct Cache {
    Work w={};
    int device=-1;
    cudaStream_t stream=nullptr;
    cudaGraphExec_t graph=nullptr;
    void clear(){
        if(!stream)return;
        cudaGraphExecDestroy(graph);
        cudaStreamDestroy(stream);
        cudaFree(w.A);cudaFree(w.col);cudaFree(w.r);cudaFree(w.partial);cudaFree(w.s);
        stream=nullptr;graph=nullptr;w={};
    }
    ~Cache(){clear();}
    void prepare(int n,int ld,int width){
        int dev;
        ensure(cudaGetDevice(&dev));
        if(device>=0&&device!=dev)throw std::runtime_error("Use a fixed CUDA device per PCG worker");
        device=dev;
        if(w.n==n&&w.width==width)return;
        clear();
        w.n=n;w.ld=ld;w.width=width;
        ensure(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        ensure(cudaMalloc(&w.A,(width+1)*ld*9*sizeof(double)));
        w.M=w.A+width*ld*9;
        ensure(cudaMalloc(&w.col,ld*width*sizeof(int)));
        ensure(cudaMalloc(&w.r,ld*5*sizeof(V)));
        w.p=w.r+ld;w.x=w.p+ld;w.ap=w.x+ld;w.z=w.ap+ld;
        ensure(cudaMalloc(&w.partial,((n+B-1)/B)*sizeof(double2)));
        ensure(cudaMalloc(&w.s,sizeof(State)));
        cudaGraph_t built;
        ensure(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        int blocks=(n+B-1)/B;
        for(int k=0;k<32;k++){
            spmv<<<blocks,B,0,stream>>>(w);
            scalar<1><<<1,B,0,stream>>>(w);
            update<false><<<blocks,B,0,stream>>>(w);
            scalar<2><<<1,B,0,stream>>>(w);
            search<<<blocks,B,0,stream>>>(w);
        }
        ensure(cudaStreamEndCapture(stream,&built));
        ensure(cudaGraphInstantiate(&graph,built,nullptr,nullptr,0));
        ensure(cudaGraphDestroy(built));
    }
};
}
extern "C" int duo_pcg(int n,int ld,int width,const int* col,const double* values,
                       const double* g,double* x,double tolerance){
    thread_local Cache cache;
    cache.prepare(n,ld,width);
    auto w=cache.w;
    auto st=cache.stream;
    State s={};s.tol=tolerance*tolerance;
    ensure(cudaMemcpyAsync(w.A,values,(width+1)*ld*9*sizeof(double),cudaMemcpyHostToDevice,st));
    ensure(cudaMemcpyAsync(w.col,col,width*ld*sizeof(int),cudaMemcpyHostToDevice,st));
    ensure(cudaMemcpyAsync(w.s,&s,sizeof(State),cudaMemcpyHostToDevice,st));
    ensure(cudaMemcpyAsync(w.r,g,n*sizeof(V),cudaMemcpyHostToDevice,st));
    update<true><<<(n+B-1)/B,B,0,st>>>(w);
    scalar<0><<<1,B,0,st>>>(w);
    for(int i=0;i<64&&!s.done;++i){
        ensure(cudaGraphLaunch(cache.graph,st));
        ensure(cudaMemcpyAsync(&s,w.s,sizeof(State),cudaMemcpyDeviceToHost,st));
        ensure(cudaStreamSynchronize(st));
    }
    if(s.done<=0)throw std::runtime_error("CUDA PCG failed to reach residual tolerance");
    ensure(cudaMemcpyAsync(x,w.x,n*sizeof(V),cudaMemcpyDeviceToHost,st));
    ensure(cudaStreamSynchronize(st));
    return s.k;
}
