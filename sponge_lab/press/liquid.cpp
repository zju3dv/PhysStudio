// Blended signed distances and surface nets for the free surface.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
constexpr int N=218, H=188, M=N*N*H;
constexpr float dx=.04f;
struct P {float x,y,z,r;};
inline int idx(int i,int j,int k){return i+j*N+k*N*N;}
inline float sq(float a){return a*a;}
inline float blend(float a,float b,float c){
    return min(a,b)-sq(max(0.f,c-fabsf(a-b)))*(.25f/c);
}
extern "C" void liquid(const P *centers,int count,float* vertices,int* quad,int* sizes){
    vector<float> phi(M,.5f);
    vector<int> id(M,-1);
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
        vertices[3*vi]=dx*(i-N/2+pos[0]/cnt);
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
