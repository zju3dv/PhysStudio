// Blended signed distances and surface nets for the free surface.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
constexpr int N=160, H=346, M=N*N*H;
constexpr float dx=.0375f;
struct P {float x,y,z,r;};
inline int idx(int i,int j,int k){return i+j*N+k*N*N;}
inline float sq(float a){return a*a;}
inline float blend(float a,float b,float c){
    return min(a,b)-sq(max(0.f,c-fabsf(a-b)))*(.25f/c);
}
extern "C" void liquid(const P *centers,int count,float h,float amp,float f,float* vertices,int* quad,int* sizes){
    vector<float> phi(M,.5f);
    vector<int> id(M,-1);
    if(h>0.002f){
        for(int i=0;i<N;i++)for(int j=0;j<N;j++){
            float x=(i-N/2)*dx,y=(j-N/2)*dx;
            float r=sqrtf(x*x+y*y);
            if(r>2.66f)continue;
            float a=hypotf(x-.29f,y-.34f),b=hypotf(x+.12f,y+.31f);
            float wave=(.079f*sinf(9.f*a-f*1.55f)+.069f*sinf(9.7f*b-f*1.38f)+.039f*cosf(r*6.6-f*1.74f))*(1.0f-r*.34f);
            float dent=-.14f*expf(-r*r*4.5f)+.11f*expf(-sq((r-.61f)/.17f));
            float ztop=max(.4f,.36f+h+.126f*expf(-12.f*(2.47f-r))+amp*(wave+dent));
            for(int k=1;k<int(ztop/dx)+6;k++){
                float z=k*dx;
                float radial=r-2.465f+max(0.f,.56f-z)*.51f;
                phi[idx(i,j,k)]=max(max(.357f-z,z-ztop),radial);
            }
        }
    }
    for(int n=0;n<count;n++){
        P p=centers[n];
        float x=p.x/dx+N/2,y=p.y/dx+N/2,z=p.z/dx;
        int d=int(p.r/dx+5.f);
        for(int i=max(1,int(x)-d);i<=min(N-2,int(x)+d);i++)
        for(int j=max(1,int(y)-d);j<=min(N-2,int(y)+d);j++)
        for(int k=max(1,int(z)-d);k<=min(H-2,int(z)+d);k++){
            float dis=dx*sqrtf(sq(i-x)+sq(j-y)+sq(k-z))-p.r;
            float &v=phi[idx(i,j,k)];
            v=blend(v,dis,.051f);
        }
    }
    const int ds[3]={1,N,N*N};
    int vi=0,fi=0;
    for(int k=0;k<H-1;k++)for(int j=0;j<N-1;j++)for(int i=0;i<N-1;i++){
        int o=idx(i,j,k);
        if(phi[o]==.5f && phi[o+1]==.5f && phi[o+N]==.5f && phi[o+N*N]==.5f && phi[o+N+1]==.5f && phi[o+N*N+1]==.5f && phi[o+N*N+N]==.5f && phi[o+N*N+N+1]==.5f)continue;
        float pos[3]={0,0,0};
        int cnt=0;
        for(int m=0;m<8;m++){
            int l=o+idx(m&1,(m>>1)&1,(m>>2)&1);
            for(int ax=0;ax<3;ax++){
                if((m>>ax)&1)continue;
                float a=phi[l],b=phi[l+ds[ax]];
                if((a<0)==(b<0))continue;
                for(int u=0;u<3;u++)pos[u]+=(m>>u)&1;
                pos[ax]+=a/(a-b);
                cnt++;
            }
        }
        if(!cnt)continue;
        id[o]=vi;
        vertices[3*vi]=14.f+dx*(i-N/2+pos[0]/cnt);
        vertices[3*vi+1]=dx*(j-N/2+pos[1]/cnt);
        vertices[3*vi+2]=dx*(k+pos[2]/cnt);
        vi++;
        for(int ax=0;ax<3;ax++){
            if((phi[o]<0)==(phi[o+ds[ax]]<0))continue;
            int a=ds[(ax+1)%3],b=ds[(ax+2)%3];
            if(phi[o]>0)swap(a,b);
            if(id[o-a]<0||id[o-b]<0||id[o-a-b]<0)continue;
            quad[4*fi]=id[o];quad[4*fi+1]=id[o-a];quad[4*fi+2]=id[o-a-b];quad[4*fi+3]=id[o-b];
            fi++;
        }
    }
    sizes[0]=vi;sizes[1]=fi;
}
