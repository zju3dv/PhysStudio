// Minimal host bridge for the OptiX 7.7 headers.
#include <cuda.h>
#include <cuda_runtime.h>
#include "image.h"
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <optix_stack_size.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>
#include <string>
#define RTX(f) do{OptixResult r=(f); if(r!=OPTIX_SUCCESS){ std::cerr << logbuf << std::endl; throw std::runtime_error(std::string(#f)+": "+optixGetErrorString(r));}}while(0)
#define CUDA(f) do{cudaError_t e=(f); if(e!=cudaSuccess)throw std::runtime_error(std::string(#f)+": "+cudaGetErrorString(e));}while(0)
struct Buffer{
    CUdeviceptr ptr=0;size_t cap=0;
    void fit(size_t n) { if(n>cap){ if(ptr) CUDA(cudaFree((void*)ptr)); CUDA(cudaMalloc((void**)&ptr,n));cap=n;} }
    void upload(const void *src,size_t n){fit(n);CUDA(cudaMemcpy((void*)ptr,src,n,cudaMemcpyHostToDevice));}
};
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record{ char h[OPTIX_SBT_RECORD_HEADER_SIZE];};
static OptixDeviceContext ctx;
static OptixPipeline pipeline;
static OptixShaderBindingTable sbt{};
static Buffer sbtbuf,tri,shut,norm,mat,accel,tmp,out,deviceScene;
static char logbuf[4096]={};
static void logMessage(unsigned int level,const char* tag,const char* msg,void*){
    if(level<3) std::cerr<< tag << " " << msg << std::endl;
}
extern "C" int start(int gpu,const char* file){
    try{
        CUDA(cudaSetDevice(gpu));
        CUDA(cudaFree(0));
        RTX(optixInit());
        OptixDeviceContextOptions options={};
        options.logCallbackFunction=&logMessage;
        options.logCallbackLevel=2;
        RTX(optixDeviceContextCreate(nullptr,&options,&ctx));
        std::ifstream in(file);
        std::string ptx((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        OptixModuleCompileOptions modOpt={};
        OptixPipelineCompileOptions pipOpt={};
        pipOpt.usesMotionBlur=1;
        pipOpt.traversableGraphFlags=OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipOpt.numPayloadValues=4;
        pipOpt.numAttributeValues=2;
        pipOpt.pipelineLaunchParamsVariableName="scene";
        pipOpt.usesPrimitiveTypeFlags=OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
        size_t len=sizeof(logbuf);
        OptixModule mod=nullptr;
        RTX(optixModuleCreate(ctx,&modOpt,&pipOpt,ptx.data(),ptx.size(),logbuf,&len,&mod));
        OptixProgramGroupDesc desc[3]={};
        desc[0].kind=OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        desc[0].raygen={mod,"__raygen__render"};
        desc[1].kind=OPTIX_PROGRAM_GROUP_KIND_MISS;
        desc[1].miss={mod,"__miss__background"};
        desc[2].kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        desc[2].hitgroup.moduleCH=mod;
        desc[2].hitgroup.entryFunctionNameCH="__closesthit__closest";
        OptixProgramGroupOptions opts={};
        OptixProgramGroup group[3]={};
        len=sizeof(logbuf);
        RTX(optixProgramGroupCreate(ctx,desc,3,&opts,logbuf,&len,group));
        OptixPipelineLinkOptions link={};
        link.maxTraceDepth=1;
        len=sizeof(logbuf);
        RTX(optixPipelineCreate(ctx,&pipOpt,&link,group,3,logbuf,&len,&pipeline));
        OptixStackSizes stack={};
        Record records[3]={};
        for(int i=0;i<3;i++){
            RTX(optixUtilAccumulateStackSizes(group[i],&stack,pipeline));
            RTX(optixSbtRecordPackHeader(group[i],records+i));
        }
        unsigned a,b,c;
        RTX(optixUtilComputeStackSizes(&stack,1,0,0,&a,&b,&c));
        RTX(optixPipelineSetStackSize(pipeline,a,b,c,1));
        sbtbuf.upload(records,sizeof(records));
        sbt.raygenRecord=sbtbuf.ptr;
        sbt.missRecordBase=sbtbuf.ptr+sizeof(Record);
        sbt.hitgroupRecordBase=sbtbuf.ptr+sizeof(Record)*2;
        sbt.missRecordCount=sbt.hitgroupRecordCount=1;
        sbt.missRecordStrideInBytes=sbt.hitgroupRecordStrideInBytes=sizeof(Record);
        return 0;
    }catch(std::exception &e){std::cerr<<e.what()<<std::endl;return -1;}
}
extern "C" int draw(int n,float3* points,float3* last,float3* normals,int *materials,float3 *image,
                    int w,int h,int samples,int caseid,float* params){
    try{
        Scene host={};
        tri.upload(points,n*sizeof(float3)*3);
        if(caseid==0)shut.upload(last,n*sizeof(float3)*3);
        CUdeviceptr timeKeys[2]={tri.ptr,shut.ptr};
        norm.upload(normals,n*sizeof(float3)*3);
        mat.upload(materials,n*sizeof(int));
        out.fit(w*h*sizeof(float3));
        host.tri=(float3*)tri.ptr;host.norm=(float3*)norm.ptr;host.material=(int*)mat.ptr;host.out=(float3*)out.ptr;
        host.width=w;host.height=h;host.scene=caseid;host.total=samples;
        host.origin=*(float3*)params;host.direction=*(float3*)(params+3);
        host.right=*(float3*)(params+6);host.up=*(float3*)(params+9);
        host.focal=params[12];host.film=params[13];host.intensity=params[14];host.haze=params[15];host.roughness=params[16];
        unsigned flags=OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
        OptixBuildInput bi={};
        bi.type=OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        bi.triangleArray.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;
        bi.triangleArray.vertexBuffers=timeKeys;
        bi.triangleArray.numVertices=3*n;
        bi.triangleArray.flags=&flags;bi.triangleArray.numSbtRecords=1;
        OptixAccelBuildOptions o={};
        o.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        if(caseid==0){o.motionOptions.numKeys=2;o.motionOptions.timeBegin=0;o.motionOptions.timeEnd=1;}
        o.operation=OPTIX_BUILD_OPERATION_BUILD;
        OptixAccelBufferSizes sizes;
        RTX(optixAccelComputeMemoryUsage(ctx,&o,&bi,1,&sizes));
        tmp.fit(sizes.tempSizeInBytes);accel.fit(sizes.outputSizeInBytes);
        RTX(optixAccelBuild(ctx,0,&o,&bi,1,tmp.ptr,sizes.tempSizeInBytes,accel.ptr,sizes.outputSizeInBytes,&host.handle,nullptr,0));
        for(int i=0;i<samples;i+=4){
            host.first=i;
            host.samples=std::min(samples-i,4);
            deviceScene.upload(&host,sizeof(host));
            RTX(optixLaunch(pipeline,0,deviceScene.ptr,sizeof(host),&sbt,w,h,1));
        }
        CUDA(cudaMemcpy(image,(void*)out.ptr,w*h*sizeof(float3),cudaMemcpyDeviceToHost));
        return 0;
    }catch(std::exception &e){std::cerr<<e.what()<<std::endl;return -1;}
}
