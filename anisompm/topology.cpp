// Surface reconstruction for a Lagrangian MPM point set.
// S. Wang et al., PACM CGIT 2019, Sec. 5. Working only on exposed
// simplices avoids instantiating every hexahedral particle core.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <vector>
#include <iostream>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <cstdint>
#include <cstring>

namespace py=pybind11;
using V=Eigen::Vector3f;
using M=Eigen::Matrix3f;
using I=std::array<int,3>;
using T=std::array<int,4>;
using E=std::array<int,2>;
using U=std::uint64_t;
template<typename A> using Array=py::array_t<A,py::array::c_style|py::array::forcecast>;
constexpr int INF=2000000000;
constexpr U mask=(U(1)<<20)-1;

static U edge_key(int a,int b) {
    return (U(std::min(a,b))<<20)|U(std::max(a,b));
}
static U face_key(int a,int b,int c) {
    if(a>b)std::swap(a,b);
    if(b>c)std::swap(b,c);
    if(a>b)std::swap(a,b);
    return (U(a)<<40)|(U(b)<<20)|U(c);
}
static const int pairs[6][2]={{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
static const int boundary[4][3]={{1,2,3},{0,3,2},{0,1,3},{0,2,1}};

template<typename A,typename X> static auto matrix(const std::vector<X>& v,int n) {
    auto a=py::array_t<A>({int(v.size()),n});
    if(sizeof(X)!=n*sizeof(A)) throw std::runtime_error("unexpected vector padding");
    if(!v.empty()) std::memcpy(a.mutable_data(),v.data(),v.size()*sizeof(X));
    return a;
}
template<typename A> static auto array(const std::vector<A>& v){
    auto a=py::array_t<A>(v.size());
    if(!v.empty())std::memcpy(a.mutable_data(),v.data(),v.size()*sizeof(A));
    return a;
}

struct SurfaceTopology {
    std::vector<V> rest;
    std::vector<T> cells;
    std::vector<I> exterior;
    std::vector<E> edges;
    std::vector<float> rest2;
    std::vector<int> broken;
    std::vector<int> phase;
    std::unordered_map<U,int> failure;
    int last=-1;
    int count=0;

    SurfaceTopology(Array<float> x,Array<int> tet,Array<int> mat) {
        if (x.ndim() != 2 || x.shape(0) < 1) throw std::invalid_argument("Expected a nonempty point array");
        int n=x.shape(0);
        if(n>int(mask)||x.ndim()!=2||x.shape(1)!=3||tet.ndim()!=2||tet.shape(1)!=4||mat.size()!=n)
            throw std::runtime_error("Expected N x 3, T x 4, N arrays");
        rest.resize(n);
        std::memcpy(rest.data(),x.data(),n*sizeof(V));
        cells.resize(tet.shape(0));
        std::memcpy(cells.data(),tet.data(),cells.size()*sizeof(T));
        phase.assign(mat.data(),mat.data()+n);
        for(T& t:cells){
            for(auto k:t)if(k<0||k>=n)throw std::runtime_error("tet index out of bounds");
            const V& p=rest[t[0]];
            if((rest[t[1]]-p).dot((rest[t[2]]-p).cross(rest[t[3]]-p))<0)std::swap(t[0],t[1]);
        }
    }

    // Sort compact packed keys once. An extra bit stores outside orientation.
    void build(){
        std::vector<U> f(cells.size()*4);
        #pragma omp parallel for
        for(int i=0;i<(int)cells.size();++i) {
            const T& t=cells[i];
            for(int j=0;j<4;++j){
                auto b=boundary[j];
                int a0=t[b[0]],a1=t[b[1]],a2=t[b[2]];
                int parity=(a0>a1)^(a0>a2)^(a1>a2);
                f[4*i+j]=(face_key(a0,a1,a2)<<1)|parity;
            }
        }
        std::sort(f.begin(),f.end());
        int incoherent=0,nonmanifold=0;
        for(size_t i=0;i<f.size();){
            U k=f[i]>>1;
            size_t j=i+1;
            while(j<f.size() && f[j]>>1==k)j++;
            if(j==i+1){
                I t={int(k>>40),int((k>>20)&mask),int(k&mask)};
                if(f[i]&1)std::swap(t[1],t[2]);
                exterior.push_back(t);
            } else if(j==i+2){
                if(f[i]==f[i+1])incoherent++;
            } else nonmanifold++;
            i=j;
        }
        f.resize(cells.size()*6);
        #pragma omp parallel for
        for(int i=0;i<(int)cells.size();++i){
            const T& t=cells[i];
            for(int j=0;j<6;j++)f[6*i+j]=edge_key(t[pairs[j][0]],t[pairs[j][1]]);
        }
        std::sort(f.begin(),f.end());
        f.resize(std::unique(f.begin(),f.end())-f.begin());
        edges.resize(f.size());
        rest2.resize(f.size());
        broken.assign(f.size(),INF);
        #pragma omp parallel for
        for(int i=0;i<(int)f.size();++i){
            int a=f[i]>>20,b=f[i]&mask;
            edges[i]={a,b};
            rest2[i]=(rest[a]-rest[b]).squaredNorm();
        }
        std::cout<<"Input "<<rest.size()<<" sites, "<<cells.size()<<" tets, "<<edges.size()
                 <<" edges, "<<exterior.size()<<" outer faces, "<<incoherent<<" flipped and "
                 <<nonmanifold<<" multi-adjacent faces"<<std::endl;
    }
    int accumulate(Array<float> x,Array<float> damage,int frame,float limit,float floor,float damage_gate){
        if(frame<=last || x.size()!=3*rest.size() || damage.size()!=rest.size())throw std::runtime_error("History mismatch");
        last=frame;
        const V* p=reinterpret_cast<const V*>(x.data());
        const float* d=damage.data();
        int fresh=0;
        #pragma omp parallel for reduction(+:fresh)
        for(int i=0;i<(int)edges.size();++i){
            if(broken[i]!=INF)continue;
            auto [a,b]=edges[i];
            float stretch2=(p[a]-p[b]).squaredNorm();
            float critical=(std::max(d[a],d[b])>=damage_gate)?limit:floor;
            if(stretch2>critical*critical*rest2[i]){
                broken[i]=frame;
                fresh++;
            }
        }
        count+=fresh;
        return count;
    }
    py::dict export_history(){
        std::vector<I> cracked;
        for(size_t i=0;i<edges.size();++i)if(broken[i]!=INF)cracked.push_back({edges[i][0],edges[i][1],broken[i]});
        py::dict d;
        d["failure"]=matrix<int>(cracked,3);
        d["exterior"]=matrix<int>(exterior,3);
        d["edge_count"]=edges.size();
        return d;
    }
    void read_history(Array<int> cracks,Array<int> outer){
        for (const Array<int>* block : {&outer, &cracks}) {
            if (block->ndim()!=2 || block->shape(1)!=3)
                throw std::invalid_argument("Expected three columns of indices");
            auto ids=block->unchecked<2>();
            for(py::ssize_t i=0;i<ids.shape(0);++i)
                for(int j=0;j<(block==&outer?3:2);++j)
                    if (ids(i,j)<0 || ids(i,j)>=int(rest.size()))
                        throw std::invalid_argument("History index out of range");
        }
        exterior.resize(outer.shape(0));
        if(!exterior.empty()) std::memcpy(exterior.data(),outer.data(),exterior.size()*sizeof(I));
        auto c=cracks.unchecked<2>();
        failure.reserve(2*cracks.shape(0)+1);
        for(int i=0;i<c.shape(0);i++)failure[edge_key(c(i,0),c(i,1))]=c(i,2);
        count=cracks.shape(0);
    }
    int when(int a,int b)const{
        auto e=failure.find(edge_key(a,b));
        return (e==failure.end())?INF:e->second;
    }

    // Welded groups within the barycentric dual. A simplex centre is shared
    // by the connected components of its surviving graph at each frame.
    struct Simplex{
        T p{};
        int n,base;
        int cut[6]{};
        V y;
        int member(int site) const {
            for(int j=0;j<n;j++) if(p[j]==site)return base+j;
            throw std::runtime_error("missing core member");
        }
    };
    struct Face {
        I refs;
        int time;
        int material;
    };
    std::vector<Simplex> simplices;
    std::vector<Face> soup;
    std::unordered_map<U,int> joint;
    std::vector<int> points;
    int slots=0;
    int single(int a){
        if(points[a]>=0)return points[a];
        Simplex m;
        m.n=1; m.p={a,0,0,0}; m.base=slots++; m.y=rest[a];
        points[a]=simplices.size();simplices.push_back(m);
        return points[a];
    }
    int insert(T p,int n,U k=0){
        if(n<4){
            auto it=joint.find(k);
            if(it!=joint.end())return it->second;
        }
        Simplex m;
        m.p=p;m.n=n;m.base=slots;slots+=n;
        m.y=V::Zero();
        int r=0;
        for(int i=0;i<n;i++){
            m.y+=rest[p[i]];
            for(int j=0;j<i;j++) m.cut[r++]=when(p[i],p[j]);
        }
        m.y/=float(n);
        int id=simplices.size();
        simplices.push_back(m);
        if(n<4)joint[k]=id;
        return id;
    }
    int edge(int a,int b){
        return insert({a,b,0,0},2,edge_key(a,b));
    }
    int tri(int a,int b,int c){
        return insert({a,b,c,0},3,face_key(a,b,c)|(U(1)<<60));
    }
    int ref(int id,int p)const{return simplices[id].member(p);}
    void emit(int a,int b,int c,int time,int material){
        soup.push_back({{a,b,c},time,material});
    }
    void setup(){
        points.assign(rest.size(),-1);
        joint.reserve(std::max(1,8*count));
        for(const auto& f:exterior){
            int a=f[0],b=f[1],c=f[2];
            int tag=phase[a]?2:0;
            int va=single(a),vb=single(b),vc=single(c);
            if(when(a,b)==INF && when(b,c)==INF && when(c,a)==INF){
                emit(ref(va,a),ref(vb,b),ref(vc,c),-1,tag);
                continue;
            }
            int center=tri(a,b,c);
            for(int j=0;j<3;j++){
                int x=f[j],y=f[(j+1)%3];
                int u=ref(single(x),x),v=ref(single(y),y);
                if(when(x,y)==INF){
                    emit(u,v,ref(center,x),-1,tag);
                }else{
                    int ab=edge(x,y);
                    emit(u,ref(ab,x),ref(center,x),-1,tag);
                    emit(ref(ab,y),v,ref(center,y),-1,tag);
                }
            }
        }
        std::vector<unsigned char> used(rest.size(),0);
        for(auto& kv:failure) used[kv.first>>20]=used[kv.first&mask]=1;
        for(const T& t:cells){
            if(!used[t[0]]&&!used[t[1]]&&!used[t[2]]&&!used[t[3]]) continue;
            int mid=-1;
            for(auto& pair:pairs){
                int i=pair[0],j=pair[1],a=t[i],b=t[j];
                if(!used[a]||!used[b])continue;
                int step=when(a,b);
                if(step==INF) continue;
                if(mid<0)mid=insert(t,4);
                int k=0;
                while(k==i||k==j)++k;
                int l=6-i-j-k;
                int e=edge(a,b),s1=tri(a,b,t[k]),s2=tri(a,b,t[l]);
                V direction=rest[b]-rest[a];
                V h=simplices[e].y;
                if((simplices[s1].y-h).cross(simplices[s2].y-h).dot(direction)<0)std::swap(s1,s2);
                for(int p:{a,b}){
                    int f0=ref(e,p),f1=ref(s1,p),f2=ref(mid,p),f3=ref(s2,p);
                    if(p==b)std::swap(f1,f3);
                    emit(f0,f1,f2,step,1);
                    emit(f0,f2,f3,step,1);
                }
            }
        }
        joint.clear();
        std::cout<<"Surface "<<simplices.size()<<" dual sites, "<<slots<<" slots, "<<soup.size()<<" potential triangles"<<std::endl;
    }
    // Wang et al. Sec. 5.4. Before the first rendered frame the complete
    // fracture history is known. Relax the reference geometry just once,
    // sharing the same centre between both sides of each future cut.
    void smooth_reference(int iterations,float amount){
        if(iterations<=0)return;
        int n=simplices.size();
        std::vector<int> site(slots);
        std::vector<unsigned char> mask(n,0);
        std::vector<std::vector<int>> adj(n);
        for(int i=0;i<n;i++){
            auto &s=simplices[i];
            for(int j=0;j<s.n;j++)site[s.base+j]=i;
        }
        for(const auto& face:soup){
            for(int i:face.refs)mask[site[i]]|=face.material==1?2:1;
            if(face.material!=1) continue;
            for(int j=0;j<3;j++){
                int a=site[face.refs[j]],b=site[face.refs[(j+1)%3]];
                adj[a].push_back(b);adj[b].push_back(a);
            }
        }
        std::vector<int> rim,inside;
        for(int i=0;i<n;i++){
            if(mask[i]<2 || simplices[i].n<=1)continue;
            auto& v=adj[i];
            std::sort(v.begin(),v.end());
            v.erase(std::unique(v.begin(),v.end()),v.end());
            if(mask[i]==3)rim.push_back(i);
            else inside.push_back(i);
        }
        // Carry the crack rim along the original surface tangent plane.
        // Bound motion to a fraction of the parent simplex to preserve
        // local folds and thin fragments around crack junctions.
        std::vector<V> initial(n),normal(n,V::Zero());
        std::vector<float> bound(n);
        for(int i=0;i<n;i++){
            auto &s=simplices[i];
            initial[i]=s.y;
            float rad=0;
            for(int k=0;k<s.n;k++)rad=std::max(rad,(rest[s.p[k]]-s.y).norm());
            bound[i]=(mask[i]==3?.57f:1.12f)*rad;
        }
        for(const auto& face:soup)if(face.material!=1){
            int a=site[face.refs[0]],b=site[face.refs[1]],c=site[face.refs[2]];
            V e=(initial[b]-initial[a]).cross(initial[c]-initial[a]);
            normal[a]+=e;normal[b]+=e;normal[c]+=e;
        }
        for(int i:rim)normal[i].normalize();
        for(const auto& group:{&rim,&inside}){
            bool border=group==&rim;
            for(int it=0;it<iterations;it++){
                for(int idx=0;idx<int(group->size());++idx){
                    int i=(*group)[(it%2==0)?idx:group->size()-1-idx];
                    V y=V::Zero();int w=0;
                    for(int j:adj[i]){
                        if(border && mask[j]!=3)continue;
                        y+=simplices[j].y;w++;
                    }
                    if(w<2)continue;
                    V current=simplices[i].y;
                    V step=(1.f-amount)*current+(amount/float(w))*y-initial[i];
                    if(border)step-=normal[i]*step.dot(normal[i]);
                    if(step.squaredNorm()>bound[i]*bound[i])step=step.normalized()*bound[i];
                    simplices[i].y=initial[i]+step;
                }
            }
        }
        std::cout<<"Rest smoothing: "<<iterations<<" passes on "<<rim.size()<<" rim and "
                 <<inside.size()<<" crack sites"<<std::endl;
    }
    py::dict frame(Array<float> x,Array<float> f,Array<float> r0,Array<float> damage,int time,
                   int smooth_steps,float mix,float rough){
        if(x.size()!=3*rest.size() || f.size()!=9*rest.size() || r0.size()!=9*rest.size() || damage.size()!=rest.size())throw std::runtime_error("array size");
        auto p=reinterpret_cast<const V*>(x.data());
        auto d=damage.data();
        auto F=f.data();
        auto B=r0.data();
        std::vector<M> orientation(rest.size());
        #pragma omp parallel for
        for(int i=0;i<(int)rest.size();i++){
            M a=Eigen::Map<const M>(F+9*i).transpose()*Eigen::Map<const M>(B+9*i);
            Eigen::JacobiSVD<M> svd(a,Eigen::ComputeFullU|Eigen::ComputeFullV);
            M q=svd.matrixU()*svd.matrixV().transpose();
            orientation[i]=q;
        }
        std::vector<int> id(slots,-1);
        std::vector<V> px(slots),X(slots);
        std::vector<float> D(slots);
        #pragma omp parallel for
        for(int i=0;i<(int)simplices.size();i++){
            auto &s=simplices[i];
            int parent[4]={0,1,2,3};
            int r=0;
            for(int a=0;a<s.n;a++)
                for(int b=0;b<a;b++)if(s.cut[r++]>time){
                    int old=parent[a],v=parent[b];
                    for(int m=0;m<s.n;m++)if(parent[m]==old)parent[m]=v;
                }
            V avg[4]={V::Zero(),V::Zero(),V::Zero(),V::Zero()};
            float dd[4]={},n[4]={};
            for(int j=0;j<s.n;j++){
                int index=s.p[j],k=parent[j];
                avg[k]+=p[index]+orientation[index]*(s.y-rest[index]);
                dd[k]+=d[index];n[k]++;
                id[s.base+j]=s.base+k;
            }
            for(int j=0;j<s.n;j++)if(n[j]>0){
                px[s.base+j]=avg[j]/n[j];
                X[s.base+j]=s.y;
                D[s.base+j]=dd[j]/n[j];
            }
        }
        std::vector<int> map(slots,-1),mats;
        std::vector<I> tris;
        std::vector<V> points,uv;
        std::vector<float> ds;
        std::vector<unsigned char> flags;
        int inner=0;
        for(const auto &face:soup){
            if(face.time>time)continue;
            I t=face.refs;
            for(int& j:t){
                int k=id[j];
                if(map[k]<0){
                    map[k]=points.size();
                    points.push_back(px[k]);uv.push_back(X[k]);
                    ds.push_back(D[k]);flags.push_back(0);
                }
                j=map[k];
                flags[j]|=(face.material==1)?2:1;
            }
            tris.push_back(t);
            mats.push_back(face.material);
            inner+=face.material==1;
        }
        // Boundary vertices are pinned during interior smoothing. On a
        // torn side, relax only along actual current mesh edges.
        std::vector<V> delta(points.size());
        std::vector<float> w(points.size());
        for(int iteration=0;iteration<smooth_steps;iteration++){
            std::fill(delta.begin(),delta.end(),V::Zero());
            std::fill(w.begin(),w.end(),0.f);
            for(const auto& t:tris){
                for(int j=0;j<3;j++){
                    int u=t[j],v=t[(j+1)%3];
                    V e=points[v]-points[u];
                    if(flags[u]!=3||flags[v]==3){delta[u]+=e;w[u]++;}
                    if(flags[v]!=3||flags[u]==3){delta[v]-=e;w[v]++;}
                }
            }
            #pragma omp parallel for
            for(int j=0;j<(int)points.size();j++)if(w[j]>0){
                float coeff=flags[j]==1?mix:rough;
                if(iteration%2==1) coeff*=flags[j]==1?-.98f:-.38f;
                points[j]+=coeff/w[j]*delta[j];
            }
        }
        py::dict result;
        result["x"]=matrix<float>(points,3);
        result["X"]=matrix<float>(uv,3);
        result["d"]=array(ds);
        result["tri"]=matrix<int>(tris,3);
        result["mat"]=array(mats);
        result["inner"]=inner;
        return result;
    }
};

PYBIND11_MODULE(_aniso_surface,m){
    py::class_<SurfaceTopology>(m,"Surface")
      .def(py::init<Array<float>,Array<int>,Array<int>>())
      .def("build",&SurfaceTopology::build)
      .def("accumulate",&SurfaceTopology::accumulate)
      .def("history",&SurfaceTopology::export_history)
      .def("set_history",&SurfaceTopology::read_history)
      .def("setup",&SurfaceTopology::setup)
      .def("smooth_reference",&SurfaceTopology::smooth_reference)
      .def("frame",&SurfaceTopology::frame);
}
