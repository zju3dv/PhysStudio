// Film rendering only. Coordinates supplied to this unit are in particle spacings.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
struct V {
    float x,y,z;
    V operator+(V b) const { return {x+b.x,y+b.y,z+b.z}; }
    V operator-(V b) const { return {x-b.x,y-b.y,z-b.z}; }
    V operator*(float a) const { return {x*a,y*a,z*a}; }
};
float dot(V a,V b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
V cross(V a,V b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
float norm2(V a) { return dot(a,a); }
V unit(V a) { return a*(1.f/std::sqrt(std::max(norm2(a),1e-28f))); }

// Cubically tapered search kernel in squared distance. The normalized central
// second moment follows sheets and jets. The covariance floor handles very
// thin sheets, and a sparse neighborhood shrinks toward an isotropic droplet.
constexpr float radius=4.25f;
struct Kernel {
    V center, width;
    float peak, xx, yy, zz, xy, yz, zx;
};
Kernel fit(int i,const V *p,const float *mass,const int *heads,const int *next,int sy,int sx) {
    float s=0, xx=0, yy=0, zz=0, xy=0, yz=0, zx=0;
    V m{};
    for(int a=-1;a<=1;a++) for(int b=-1;b<=1;b++) for(int c=-1;c<=1;c++)
    for(int j=heads[a*sx+b*sy+c]; j>=0; j=next[j]) {
        V d=p[j]-p[i];
        float t=1.f-norm2(d)/(radius*radius);
        if (t<=0) continue;
        float w=mass[j]*t*t*t;
        V wd=d*w;
        s+=w; m=m+wd;
        xx+=wd.x*d.x; yy+=wd.y*d.y; zz+=wd.z*d.z;
        xy+=wd.x*d.y; yz+=wd.y*d.z; zx+=wd.z*d.x;
    }
    m=m*(1.f/s);
    float a=std::min(1.f,std::max(0.f,(s-mass[i])/12.f));
    float base=.12f*std::pow(mass[i],2.f/3.f)+.115f*a;
    float scale=.88f*a;
    xx=base+scale*(xx/s-m.x*m.x);
    yy=base+scale*(yy/s-m.y*m.y);
    zz=base+scale*(zz/s-m.z*m.z);
    xy=scale*(xy/s-m.x*m.y);
    yz=scale*(yz/s-m.y*m.z);
    zx=scale*(zx/s-m.z*m.x);
    float det=xx*(yy*zz-yz*yz)-xy*(xy*zz-yz*zx)+zx*(xy*yz-yy*zx);
    float h=1.f/det;
    // Mild displacement toward the local mean damps the sampling pattern.
    return {p[i]+m*.14f, {std::sqrt(xx),std::sqrt(yy),std::sqrt(zz)},
        mass[i]*.063493636f*std::sqrt(h),
        h*(yy*zz-yz*yz), h*(xx*zz-zx*zx), h*(xx*yy-xy*xy),
        h*(yz*zx-xy*zz), h*(zx*xy-yz*xx), h*(xy*yz-zx*yy)};
}

struct Sample { V p,g; };
struct Mesh {
    std::vector<V> position,normal;
    double volume=0, slope=0;
    bool write;
    void triangle(Sample a,Sample b,Sample c) {
        V f=cross(b.p-a.p,c.p-a.p);
        volume+=double(dot(a.p,f))/6.;
        slope+=1.5*std::sqrt(norm2(f)/std::max(norm2(a.g+b.g+c.g),1.e-12f));
        if (write) {
            position.insert(position.end(),{a.p,b.p,c.p});
            normal.insert(normal.end(),{unit(a.g),unit(b.g),unit(c.g)});
        }
    }
    void polygon(Sample *s,int n) {
        V g{},p{};
        for(int i=0;i<n;i++) {
            p=p+s[i].p; g=g+s[i].g;
        }
        if(n==3) triangle(s[0],s[1],s[2]);
        else if(n==4) {
            int i=norm2(s[0].p-s[2].p)>norm2(s[1].p-s[3].p);
            triangle(s[i],s[i+1],s[i+2]);
            triangle(s[i],s[i+2],s[(i+3)%4]);
        } else {
            Sample mid{p*(1.f/n),g*(1.f/n)};
            for(int i=0;i<n;i++) triangle(mid,s[i],s[(i+1)%n]);
        }
    }
};

// Corner bits are x,y,z in increasing order. Face loops use the same axes
// in neighboring cells. Decide a four-crossing face at its bilinear saddle.
constexpr int face[6][4]={{0,1,3,2},{4,5,7,6},{0,1,5,4},{2,3,7,6},{0,2,6,4},{1,3,7,5}};
constexpr int edges[6][4]={{0,5,1,4},{2,7,3,6},{0,9,2,8},{1,11,3,10},{4,10,6,8},{5,11,7,9}};
constexpr int lower[12]={0,2,4,6,0,1,4,5,0,1,2,3};
struct Grid {
    int nx,ny,nz;
    float dx;
    float *field;
    int index(int i,int j,int k) const {return (i*ny+j)*nz+k;}
    void splat(Kernel a) {
        V l=(a.center-a.width*3.8f)*(1.f/dx), u=(a.center+a.width*3.8f)*(1.f/dx);
        int k0=std::max(0,int(l.z)+1), k1=std::min(nz-1,int(u.z));
        for(int i=std::max(0,int(l.x)+1); i<=std::min(nx-1,int(u.x));i++) {
            float x=i*dx-a.center.x;
            for(int j=std::max(0,int(l.y)+1); j<=std::min(ny-1,int(u.y));j++) {
                float y=j*dx-a.center.y;
                float r=x*(a.xx*x+2*a.xy*y)+a.yy*y*y, q=2*(a.zx*x+a.yz*y);
                float *out=field+index(i,j,0);
                // Restrict the contiguous inner loop to the kernel ellipsoid.
                float mid=-.5f*q/a.zz, w2=mid*mid+(14.44f-r)/a.zz;
                if(w2<=0) continue;
                float w=std::sqrt(w2);
                int left=std::max(k0,int((mid+a.center.z-w)/dx)+1);
                int right=std::min(k1,int((mid+a.center.z+w)/dx));
                for(int k=left;k<=right;k++) {
                    float z=k*dx-a.center.z;
                    float d=r+z*(q+a.zz*z);
                    out[k]+=a.peak*std::exp(-.5f*d);
                }
            }
        }
    }
    V grad(int o) const {
        auto diff=[&](int a){
            return (8*(field[o-a]-field[o+a])+field[o+2*a]-field[o-2*a])/(12*dx);
        };
        return {diff(ny*nz),diff(nz),diff(1)};
    }
    Mesh extract(float level,bool write) const {
        Mesh mesh{};
        mesh.write=write;
        int st[]={ny*nz,nz,1};
        int off[8];
        for(int a=0;a<8;a++) off[a]=index(a&1,(a>>1)&1,a>>2);
        for(int i=2;i<nx-3;i++) for(int j=2;j<ny-3;j++) for(int k=2;k<nz-3;k++) {
            int o=index(i,j,k);
            float d[8];
            int mask=0;
            for(int a=0;a<8;a++) {
                d[a]=field[o+off[a]]-level;
                mask|=int(d[a]>0)<<a;
            }
            if(mask==0||mask==255) continue;
            // Use the face orientation to direct each segment consistently,
            // even at a saddle where the interpolated gradient can vanish.
            int links[12]={};
            for(int a=0;a<6;a++) {
                const int *v=face[a];
                int e[4],n=0;
                for(int b=0;b<4;b++) {
                    if((d[v[b]]>0)!=(d[v[(b+1)&3]]>0)) e[n++]=b;
                }
                auto join=[&](int b,int c){
                    bool outward=(a==1||a==2||a==5);
                    if((d[v[b]]>0)==outward) std::swap(b,c);
                    links[edges[a][b]]=edges[a][c]+1;
                };
                if(n==2) join(e[0],e[1]);
                if(n==4) {
                    int shift=d[v[0]]*d[v[2]] < d[v[1]]*d[v[3]];
                    join(e[shift],e[shift+1]); join(e[shift+2],e[(shift+3)&3]);
                }
            }
            for(int a=0;a<12;a++) if(links[a]) {
                Sample s[12]; int n=0,b=a;
                do {
                    int axis=b/4,v=lower[b],w=v+(1<<axis);
                    float t=std::clamp(d[v]/(d[v]-d[w]),.001f,.999f);
                    int start=o+off[v];
                    V pos{float(i+(v&1)),float(j+((v>>1)&1)),float(k+(v>>2))};
                    V dir{float(axis==0),float(axis==1),float(axis==2)};
                    s[n++]={(pos+dir*t)*dx,grad(start)*(1-t)+grad(start+st[axis])*t};
                    int next=links[b]-1;
                    links[b]=0; b=next;
                } while(b!=a);
                mesh.polygon(s,n);
            }
        }
        return mesh;
    }
};
} // namespace

extern "C" void density(int n,const V *p,const float *mass,int nx,int ny,int nz,float dx,float *f) {
    Grid grid{nx,ny,nz,dx,f};
    int sx=int(nx*dx/radius)+3,sy=int(ny*dx/radius)+3,sz=int(nz*dx/radius)+3;
    std::vector<int> heads(sx*sy*sz,-1),next(n),id(n);
    for(int i=0;i<n;i++) {
        int cell=((int(p[i].x/radius)+1)*sy+int(p[i].y/radius)+1)*sz+int(p[i].z/radius)+1;
        id[i]=cell; next[i]=heads[cell]; heads[cell]=i;
    }
    for(int i=0;i<n;i++) grid.splat(fit(i,p,mass,heads.data()+id[i],next.data(),sz,sy*sz));
}
extern "C" Mesh *contour(int nx,int ny,int nz,float dx,float *f,float level,double target,int *size) {
    Grid grid{nx,ny,nz,dx,f};
    // Coarea formula gives -d(volume)/d(level). Account for mesh discretization
    // as well as the volume lost to kernel smoothing.
    for(int i=0;i<2;i++) {
        Mesh m=grid.extract(level,false);
        if(std::abs(m.volume-target)<target*.0005 || m.slope<1e-12) break;
        level+=std::clamp(float((m.volume-target)/m.slope),-.4f*level,.4f*level);
    }
    Mesh *out=new Mesh(grid.extract(level,true));
    *size=out->position.size()/3;
    return out;
}
extern "C" void export_mesh(Mesh *m,V *p,V *g) {
    std::copy(m->position.begin(),m->position.end(),p);
    std::copy(m->normal.begin(),m->normal.end(),g);
    delete m;
}
