// Perspective ray tracing in isotropic coordinates. All distances in GM1/c^2.
#include <cuda_runtime.h>
#include <math.h>
#define D __device__ __forceinline__
using V = float3;
constexpr float tau=6.28318530718f;
D V v3(float x,float y,float z){return make_float3(x,y,z);}
D V operator+(V a,V b){return v3(a.x+b.x,a.y+b.y,a.z+b.z);}
D V operator-(V a,V b){return v3(a.x-b.x,a.y-b.y,a.z-b.z);}
D V operator*(V a,float b){return v3(a.x*b,a.y*b,a.z*b);}
D V operator*(V a,V b){return v3(a.x*b.x,a.y*b.y,a.z*b.z);}
D float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
D float norm(V a){return sqrtf(dot(a,a));}
D V unit(V a){return a*rsqrtf(dot(a,a));}
D float sat(float x){return fminf(1,fmaxf(x,0));}
D float ease(float x){float t=sat(x);return t*t*(3-2*t);}
D V mix(V a,V b,float t){return a+(b-a)*t;}
D V read3(const float* a){return v3(a[0],a[1],a[2]);}
struct Body { V center,velocity; float mass,edge; const float* emission; };
struct Scene {Body a,b; V pos,forward,right,up; float width,step,dist,offset; int mode;
              const V *stars,*source; };
D Scene params(const float* w,const V* stars,const V* galaxy,const float* a,const float* b){
    Scene s;
    s.a={read3(w),read3(w+6),w[12],w[14],a};
    s.b={read3(w+3),read3(w+9),w[13],w[15],b};
    s.pos=read3(w+16); s.forward=read3(w+19); s.right=read3(w+22); s.up=read3(w+25);
    s.width=w[28]; s.step=w[29]; s.dist=w[30]; s.mode=(int)w[31];
    s.offset=w[32];s.stars=stars; s.source=galaxy;
    return s;
}
D float index(float u){float a=1+u;return a*a*a/(1-u);}
D V gradient(V r,float M) {
    float inv=rsqrtf(dot(r,r)),u=.5f*M*inv;
    return r*(-inv*inv*u*(4-2*u)/(1-u*u));
}
template<bool pair>
D V bend(const Scene& s,V p,V v) {
    V g=gradient(p-s.a.center,s.a.mass);
    if(pair)g=g+gradient(p-s.b.center,s.b.mass);
    return g-v*dot(g,v);
}
// Classical RK4 in Euclidean arclength. Normalize to remove accumulated drift.
template<bool pair>
D void advance(const Scene& s,V& p,V& v,float h){
    V a=bend<pair>(s,p,v);
    V v2=v+a*(.5f*h),b=bend<pair>(s,p+v*(.5f*h),v2);
    V v3=v+b*(.5f*h),c=bend<pair>(s,p+v2*(.5f*h),v3);
    V v4=v+c*h,d=bend<pair>(s,p+v3*h,v4);
    p=p+(v+(v2+v3)*2.f+v4)*(h/6);
    v=unit(v+((a+d)+(b+c)*2.f)*(h/6));
}
// Leading weak-field correction from a finite outward point to infinity.
D V tail(V p,V v,float M){
    float r=norm(p),b=dot(p,v);
    return (v*b-p)*(2*M/(r*(r+b)));
}
D V bilerp(const V *image,int nx,int ny,float x,float y){
    int i=(int)floorf(x),j=(int)floorf(y);
    int l=(i+nx)%nx,r=(l+1)%nx;
    int t=max(0,min(j,ny-2))*nx;
    return mix(mix(image[t+l],image[t+r],x-i),mix(image[t+nx+l],image[t+nx+r],x-i),y-j);
}
D V sky(const Scene& s,V v){
    float u=atan2f(v.x,v.y)/tau,w=asinf(fmaxf(-1,fminf(1,v.z)))/tau;
    V col=bilerp(s.stars,4096,2048,4096*(u+.5f)-.5f,1024-4096*w-.5f);
    if(s.mode==1){
        col=col*.81f;
        if(v.y>0 && fmaxf(fabsf(v.x),fabsf(v.z))<.22f*v.y){
            float k=1536/(.445f*v.y);
            V gal=bilerp(s.source,1536,1536,767.5f+k*v.x,767.5f-k*v.z);
            float core=ease(1-11*hypotf(v.x,v.z));
            col=col+gal*mix(v3(.61f,1.14f,1.72f),v3(1.47f,.91f,.51f),core);
        }
    }else col=col*(s.mode==2?.14f:.23f);
    return col;
}
// Dimensionless areal radius R and orbital time in the local mass units.
D float sample_disk(const float* data,float R,float angle,float delay){
    float u=2048/tau*(angle+delay/(R*sqrtf(R)));
    float t=fminf(1022.99f,fmaxf(0,logf(R/6)*(1024/1.79175946923f)-.5f));
    int k=(int)floorf(u),j=(int)t;
    float a=u-k,b=t-j;
    int i=j*2048+(k&2047),l=j*2048+((k+1)&2047);
    return ((1-a)*data[i]+a*data[l])*(1-b)+((1-a)*data[i+2048]+a*data[l+2048])*b;
}
struct Light {V rgb;float T;};
D void disk(const Body& b,bool blue,V pos,V view,float delay,float dist,Light& L){
    V x=(pos-b.center)*(1/b.mass);
    float r=norm(x);
    if(r<4.94f || r>b.edge)return;
    float R=r+1+.25f/r;
    if(R<=6||R>=b.edge)return;
    // Circular emitters, direction followed backwards from the observer.
    V flow=v3(-x.y,x.x,0)*(rsqrtf(R-2)/r);
    float doppler=sqrtf(1-3/R)/((1+dot(view,flow))*(1+dot(view,b.velocity)));
    doppler*=(dist+.5f)/(dist-.5f);
    float f=sample_disk(b.emission,R,atan2f(x.y,x.x),delay/b.mass);
    float grain=expf(.89f*f-.20f);
    float y=8/R;
    float flux=y*y*y*(1-sqrtf(6/R))*7.8f;
    float edge=ease((b.edge-R)/(.30f*b.edge))*ease((R-6)*3);
    float absorb=edge*(1-expf(-2.45f*powf(grain,.46f)));
    float heat=powf(flux*grain,.25f)*doppler;
    float lum=(blue?1.87f:1.52f)*powf(heat,4.f);
    V color=blue?mix(v3(.024f,.082f,.46f),v3(.18f,.60f,1),ease((heat-.25f)*1.1f))
                :mix(v3(.77f,.021f,.009f),v3(1,.255f,.045f),ease((heat-.22f)*1.28f));
    color=mix(color,blue?v3(.76f,.95f,1):v3(1,.75f,.45f),ease((heat-.86f)*1.28f));
    L.rgb=L.rgb+color*(lum*L.T*absorb);
    L.T*=1-absorb;
}
D void crossing(const Scene& s,V p,V v,V q,V w,float h,float delay,float dt,Light& L){
    V C=v*h,B=(q-p)*3-C*2-w*h,A=(p-q)*2+C+w*h;
    float t=p.z/(p.z-q.z);
    t=sat(t-(((A.z*t+B.z)*t+C.z)*t+p.z)/((3*A.z*t+2*B.z)*t+C.z));
    V x=((A*t+B)*t+C)*t+p;
    V d=unit(A*(3*t*t)+B*(2*t)+C);
    disk(s.a,false,x,d,delay+t*dt,s.dist,L);
    if(s.mode==2)disk(s.b,true,x,d,delay+t*dt,s.dist,L);
}
// Optically thin, compact emitter around each photon sphere.
D void glow(float r,bool blue,float step,float cosine,Light& L){
    if(r>3.5f)return;
    float t=(r-1.8660254f)*2.6f;
    float g=step*.092f*expf(-t*t-10*cosine*cosine);
    L.rgb=L.rgb+(blue?v3(.07f,.35f,1):v3(1,.3f,.042f))*(L.T*g);
}

template<bool pair,bool diagnostic>
D V trace(const Scene& s,V v,float* out=nullptr){
    V p=s.pos;
    Light L={v3(0,0,0),1};
    float delay=-s.dist-s.offset;
    int status=-1;
    float low=1.e6f;
    int it=0;
    for(;it<(diagnostic?1400:440);it++){
        float a=norm(p-s.a.center),b=pair?norm(p-s.b.center):1.e6f;
        low=fminf(a,low);
        if(a<.87f*s.a.mass || (pair && b<.87f*s.b.mass)){status=0;break;}
        if(dot(p,p)>512*512 && dot(p,v)>0){
            status=1;
            V dir=v+tail(p-s.a.center,v,s.a.mass);
            if(pair)dir=dir+tail(p-s.b.center,v,s.b.mass);
            v=unit(dir);
            if(!diagnostic)L.rgb=L.rgb+sky(s,v)*L.T;
            break;
        }
        float h=s.step*fminf(a,b);
        V q=p,w=v;
        advance<pair>(s,q,w,h);
        if(!diagnostic && s.mode!=1){
            V mid=(p+q)*.5f;
            float r=norm(mid-s.a.center)/s.a.mass;
            float dt=h*index(.5f/r);
            glow(r,false,h/s.a.mass,dot(unit(mid-s.a.center),v),L);
            if(pair){
                float t=norm(mid-s.b.center)/s.b.mass;
                dt*=index(.5f/t);
                glow(t,true,h/s.b.mass,dot(unit(mid-s.b.center),v),L);
            }
            if((q.z<0)!=(p.z<0))crossing(s,p,v,q,w,h,delay,dt,L);
            delay+=dt;
            if(L.T<.0001f)break;
        }
        p=q;v=w;
    }
    if(diagnostic){
        out[0]=status;out[1]=it;out[2]=low;out[3]=atan2f(v.x,v.y);
    }
    return L.rgb;
}
__global__ void test(float *out,const float* impact,int n,float D0,float step){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    Scene s={};
    s.pos=v3(0,-D0,0);s.a.mass=1;s.step=step;
    float x=impact[i]/(D0*index(.5f/D0));
    trace<false,true>(s,v3(x,sqrtf(1-x*x),0),out+4*i);
}
extern "C" int check(float* out,const float* impact,int n,float dist,float step){
    test<<<(n+127)/128,128>>>(out,impact,n,dist,step);
    return cudaDeviceSynchronize();
}

template<bool pair>
__global__ void shoot(V* output,int nx,int ny,int ss,const float* w,const V* stars,
                      const V* source,const float* a,const float* b){
    int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y;
    if(i>=nx || j>=ny)return;
    V col=v3(0,0,0);
    for(int y=0;y<ss;y++) for(int x=0;x<ss;x++){
        Scene s=params(w+33*(y*ss+x),stars,source,a,b);
        float dx=i+(x+.5f)/ss-.5f*nx, dy=.5f*ny-j-(y+.5f)/ss;
        V dir=unit(s.forward*s.dist+(s.right*dx+s.up*dy)*(s.width/nx));
        col=col+trace<pair,false>(s,dir);
    }
    output[j*nx+i]=col*(1.f/(ss*ss));
}
extern "C" int film(V* output,int nx,int ny,int ss,const float* w,const V* stars,
                    const V* source,const float *a,const float *b,int pair){
    dim3 grid((nx+15)/16,(ny+7)/8),block(16,8);
    if(pair)shoot<true><<<grid,block>>>(output,nx,ny,ss,w,stars,source,a,b);
    else shoot<false><<<grid,block>>>(output,nx,ny,ss,w,stars,source,a,b);
    return cudaDeviceSynchronize();
}
