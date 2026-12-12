// Implicit FEM / material point coupling. All positions and energies are in SI.
// See Li et al., A Dynamic Duo of Finite Elements and Material Points, sec. 4.
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <unordered_map>
#include <cstdio>

#ifdef DUO_CUDA_PCG
extern "C" int duo_pcg(int,int,int,const int*,const double*,const double*,double*,double);
#endif
namespace duo {
using V = Eigen::Vector3d;
using M = Eigen::Matrix3d;
using Mat2 = Eigen::Matrix2d;
using Pair = Eigen::Matrix<double,3,2>;
using V2 = Eigen::Vector2d;
using Points = std::vector<V>;
using Indices = std::array<int,3>;
using std::max;
using std::min;
using std::vector;
static const M I=M::Identity();
static const V zero=V::Zero();
static double inf(const V& v){return v.cwiseAbs().maxCoeff();}
static double norm(const Points& p){double r=0;for(const auto& x:p) r=max(r,inf(x));return r;}
static double dot(const Points& a,const Points& b){
    double s=0;
    for(size_t i=0;i<a.size();++i) s+=a[i].dot(b[i]);
    return s;
}
static void check(bool condition,const char *msg){if(!condition) throw std::runtime_error(msg);}

// Block Hessian after exact elimination of the independent particle blocks.
// Keep the sparsity pattern between Newton iterations, adding fill as needed.
struct System {
    struct Block {int col; M a;};
    int n;
    vector<int> index;
    vector<vector<Block>> rows;
    Points g;
    System(int n): n(n), index(n<3000?n*n:0,-1),rows(n),g(n){
        for(int i=0;i<n;++i){rows[i].reserve(20);block(i,i);}
    }
    M& block(int i,int j){
        auto& row=rows[i];
        if(index.empty()){
            for(auto &b:row)if(b.col==j)return b.a;
            row.push_back({j,M::Zero()});
            return row.back().a;
        }
        int& k=index[i*n+j];
        if(k<0){
            k=int(row.size());
            row.push_back({j,M::Zero()});
        }
        return row[k].a;
    }
    void reset(){
        std::fill(g.begin(),g.end(),zero);
        for(auto& r:rows) for(auto& b:r) b.a.setZero();
    }
    int solve(Points& x,double error){
        x.assign(n,zero);
#ifdef DUO_CUDA_PCG
        if(n>=1024){
            int width=0,ld=(n+31)/32*32;
            for(auto& r:rows)width=max(width,int(r.size()));
            width=(width+3)/4*4;
            vector<int> cols(width*ld,-1);
            vector<double> values((width+1)*9*ld);
            auto put=[&](int i,int j,const M& block){
                for(int a=0;a<3;++a)for(int b=0;b<3;++b)
                    values[(9*j+3*a+b)*ld+i]=block(a,b);
            };
            for(int i=0;i<n;++i){
                put(i,width,rows[i][0].a.inverse());
                int j=0;
                for(auto& b:rows[i]){
                    cols[j*ld+i]=b.col;
                    put(i,j++,b.a);
                }
            }
            return duo_pcg(n,ld,width,cols.data(),values.data(),g[0].data(),x[0].data(),error);
        }
#endif
        Points r=g,z(n),p(n),Ap(n);
        vector<M> inv(n);
        for(int i=0;i<n;++i){
            inv[i]=rows[i][0].a.inverse();
            p[i]=z[i]=inv[i]*r[i];
        }
        double rs=dot(r,z), stop=dot(r,r)*error*error;
        if(rs==0.)return 0;
        for(int k=0;k<512;++k){
            for(int i=0;i<n;++i){
                V t=zero;
                for(auto& b:rows[i]) t.noalias()+=b.a*p[b.col];
                Ap[i]=t;
            }
            double den=dot(p,Ap);
            check(den>0 && std::isfinite(den),"invalid Hessian in PCG");
            double a=rs/den;
            for(int i=0;i<n;++i){
                x[i]-=a*p[i];
                r[i]-=a*Ap[i];
            }
            if(dot(r,r)<=stop) return k+1;
            for(int i=0;i<n;++i)z[i].noalias()=inv[i]*r[i];
            double next=dot(r,z);
            for(int i=0;i<n;++i)p[i]=z[i]+(next/rs)*p[i];
            rs=next;
        }
        return 512;
    }
};
struct Face{
    Indices id;
    V2 grad[3];
    double k,mu;
    double init(const V* X,double stiffness){
        V u=X[id[1]]-X[id[0]],v=X[id[2]]-X[id[0]];
        double area2=u.cross(v).norm();
        check(area2>1e-14,"degenerate rest triangle");
        grad[1]=V2(1./u.norm(),-u.dot(v)/(u.norm()*area2));
        grad[2]=V2(0.,u.norm()/area2);
        grad[0]=-grad[1]-grad[2];
        k=.5*area2*stiffness;
        return .5*area2;
    }
    // .5 k ||F - polar(F)||^2. Project Hessian onto PSD cone in
    // the skew in-plane and two out-of-plane singular directions.
    double energy(const Points& x,System* s)const{
        Pair F=(x[id[1]]-x[id[0]])*grad[1].transpose()
              +(x[id[2]]-x[id[0]])*grad[2].transpose();
        Mat2 G=F.transpose()*F;
        V n=F.col(0).cross(F.col(1));
        double det=n.norm();
        if(det<1e-12)return INFINITY;
        double trace=sqrt(G.trace()+2*det);
        Mat2 U=(G+det*Mat2::Identity())/trace;
        Pair R=F*U.inverse();
        Pair diff=F-R;
        if(s){
            n/=det;
            Mat2 inv=Mat2::Identity();
            double d=sqrt(max(0.,trace*trace-4*det)), a=.5*(trace+d), b=det/a;
            if(b>=1.) inv=U.inverse();
            else if(a>1.) inv+=(1./a-1.)*(U-b*Mat2::Identity())/max(1e-15,d);
            V skew[3];
            for(int i=0;i<3;++i)
                skew[i]=R.col(1)*grad[i].x()-R.col(0)*grad[i].y();
            M nn=n*n.transpose();
            for(int i=0;i<3;++i){
                s->g[id[i]]+=k*(diff*grad[i]);
                for(int j=0;j<3;++j)
                    s->block(id[i],id[j])+=k*(grad[i].dot(grad[j])*I
                        -skew[i]*skew[j].transpose()/max(2.,trace)
                        -grad[i].dot(inv*grad[j])*nn);
            }
        }
        return .5*k*diff.squaredNorm();
    }
};
struct Hinge{
    int id[4];
    double k,rest;
    double angle(const Points& x,V *grad=nullptr) const{
        const V a=x[id[0]], e=x[id[1]]-a,u=x[id[2]]-a,v=x[id[3]]-a;
        const V l=e.cross(u),r=v.cross(e);
        double len=e.norm();
        if(grad){
            grad[2]=-len*l/l.squaredNorm();
            grad[3]=-len*r/r.squaredNorm();
            grad[1]=-(u.dot(e)*grad[2]+v.dot(e)*grad[3])/e.squaredNorm();
            grad[0]=-grad[1]-grad[2]-grad[3];
        }
        return atan2(e.dot(l.cross(r)),len*l.dot(r));
    }
    double energy(const Points& x,System *s)const{
        V g[4];
        double th=std::remainder(angle(x,s?g:nullptr)-rest,2*M_PI);
        // Positive Gauss-Newton part of signed dihedral bending Hessian.
        if(s)for(int i=0;i<4;++i){
            s->g[id[i]]+=k*th*g[i];
            for(int j=0;j<4;++j)
                s->block(id[i],id[j])+=k*g[i]*g[j].transpose();
        }
        return .5*k*th*th;
    }
};

struct Box{
    V lo=V::Constant(INFINITY),hi=V::Constant(-INFINITY);
    void add(const V& p){lo=lo.cwiseMin(p);hi=hi.cwiseMax(p);}
    double excess(const V& v)const{return max((lo-v).maxCoeff(),(v-hi).maxCoeff());}
    void expand(double d){lo.array()-=d;hi.array()+=d;}
    bool overlaps(const Box& b)const{
        return (lo.array()<=b.hi.array()).all() && (hi.array()>=b.lo.array()).all();
    }
};
struct Tree{
    struct Node{Box box;int face,end;};
    vector<Box> boxes;
    vector<Node> nodes;
    void build(int *ids,int n){
        Box box;
        for(int i=0;i<n;++i){
            box.add(boxes[ids[i]].lo);
            box.add(boxes[ids[i]].hi);
        }
        int k=int(nodes.size());
        nodes.push_back({box,n==1?ids[0]:-1,0});
        if(n>1){
            int axis;
            (box.hi-box.lo).maxCoeff(&axis);
            std::nth_element(ids,ids+n/2,ids+n,[&](int i,int j){
                return boxes[i].lo[axis]+boxes[i].hi[axis]<boxes[j].lo[axis]+boxes[j].hi[axis];
            });
            build(ids,n/2);
            build(ids+n/2,n-n/2);
        }
        nodes[k].end=int(nodes.size());
    }
    void init(){
        vector<int> ids(boxes.size());
        for(size_t i=0;i<ids.size();++i) ids[i]=int(i);
        build(ids.data(),int(ids.size()));
    }
    template<typename Func>void query(const Box& b,Func fn)const{
        for(int i=0;i<int(nodes.size());){
            const Node& node=nodes[i];
            if(!b.overlaps(node.box))i=node.end;
            else{if(node.face>=0)fn(node.face);++i;}
        }
    }
};
static V interp(const Points& x,const Indices& id,const V& w){
    return x[id[0]]*w[0]+x[id[1]]*w[1]+x[id[2]]*w[2];
}
// Barycentric coordinates of orthogonal projection onto the closed triangle.
static V closest(const V& p,const V& a,const V& b,const V& c){
    const V ab=b-a,ac=c-a,ap=p-a;
    double d1=ab.dot(ap),d2=ac.dot(ap);
    if(d1<=0&&d2<=0)return V(1,0,0);
    const V bp=p-b;
    double d3=ab.dot(bp),d4=ac.dot(bp);
    if(d3>=0&&d4<=d3)return V(0,1,0);
    double vc=d1*d4-d3*d2;
    if(vc<=0&&d1>=0&&d3<=0){
        double t=d1/(d1-d3);
        return V(1-t,t,0);
    }
    const V cp=p-c;
    double d5=ab.dot(cp),d6=ac.dot(cp);
    if(d6>=0&&d5<=d6)return V(0,0,1);
    double vb=d5*d2-d1*d6;
    if(vb<=0&&d2>=0&&d6<=0){
        double t=d2/(d2-d6);
        return V(1-t,0,t);
    }
    double va=d3*d6-d5*d4;
    if(va<=0&&(d4>=d3)&&(d5>=d6)){
        double t=(d4-d3)/((d4-d3)+(d5-d6));
        return V(0,1-t,t);
    }
    double inv=1./(va+vb+vc);
    return V(va*inv,vb*inv,vc*inv);
}
// Conservative advancement with a separating plane at the closest point.
// Vertex paths are linear in each Newton step, including affine motion.
static double ccd(const V& p,const V& d,const Points& x,const Points* dx,
                  const Indices& id,double r,double bound,double safety=.9){
    V rel[3],q[3];
    for(int i=0;i<3;++i){
        rel[i]=d;
        if(dx)rel[i]-=(*dx)[id[i]];
        q[i]=p-x[id[i]];
    }
    double t=0.;
    for(int it=0;it<32;++it){
        V a=q[0]+t*rel[0],b=q[1]+t*rel[1],c=q[2]+t*rel[2];
        V w=closest(zero,a,b,c);
        V n=w[0]*a+w[1]*b+w[2]*c;
        double len=n.norm(),gap=len-r;
        if(gap<=1e-13*r)break;
        double speed=-min({n.dot(rel[0]),n.dot(rel[1]),n.dot(rel[2])})/len;
        if(speed<=0.)return bound;
        double step=gap/speed;
        if(t+step>bound)return bound;
        t+=step;
        if(step<1e-7)break;
    }
    return min(bound,safety*t);
}
struct Pairing{
    int face;
    V w,n;
    double lag=0.;
};
struct Link{int index; M cross;};
struct Particle{
    int id;
    Box swept;
    V start,goal,y,delta,g;
    M inv;
    vector<Link> links;
    vector<Pairing> pairs;
    void link(int index,const M& m){
        for(auto& b:links)if(b.index==index){b.cross+=m;return;}
        links.push_back({index,m});
    }
};
struct Forces{
    V fn=zero,ft=zero,vb=zero;
    double weight=0.,mingap=INFINITY;
    int contacts=0;
};

struct Solver{
    int nv,nf,np,maxiter;
    const V *rest,*body,*loads,*targets,*px,*pv,*hat;
    V *xout,*vout,*fn,*ft,*vb,*hout,*forces;
    const int *pinned;
    double *stats;
    bool rigid;
    double dt,r,dh,kappa,eps,tol,K,pm,floor_z;
    V gravity,center;
    vector<Face> faces;
    vector<Hinge> hinges;
    vector<double> mass;
    vector<Particle> particles;
    vector<Box> bounds;
    double mesh_excess=0.,point_excess=0.;
    Points x0,x,pred,dx,base,trial;
    Points q,dq;
    System sys;
    int iters=0,cgs=0,frozen=0,cuts=0;
    double residual=0.,presidual=0.;
#ifdef DUO_MULTI
    #include "fem_multi.cpp"
#endif
    Solver(const int *size,const double *par,void** ptr):
        nv(size[0]),nf(size[1]),np(size[2]),maxiter(size[3]),
        rest((V*)ptr[0]),body((V*)ptr[1]),loads((V*)ptr[2]),targets((V*)ptr[3]),
        px((V*)ptr[4]),pv((V*)ptr[5]),hat((V*)ptr[6]),
        xout((V*)ptr[7]),vout((V*)ptr[8]),fn((V*)ptr[9]),ft((V*)ptr[10]),
        vb((V*)ptr[11]),hout((V*)ptr[12]),forces((V*)ptr[13]),
        pinned((int*)ptr[14]),stats((double*)ptr[15]),rigid(size[4]!=0),
        dt(par[0]),r(par[1]),dh(par[2]),kappa(par[3]),eps(par[4]*dt),tol(par[5]),
        K(par[6]),pm(par[7]/(dt*dt)),floor_z(par[18]),gravity(par[8],par[9],par[10]),
        center(par[11],par[12],par[13]),faces(nf),mass(nv,0.),
        x0(xout,xout+nv),x(x0),pred(nv),dx(nv),base(nv),trial(nv),
        q(4),sys(rigid?4:nv){
        static_assert(sizeof(V)==24 && sizeof(Indices)==12);
        self_dhat=par[19];self_mu=par[20];
        const auto *tri=(const Indices*)ptr[16];
        const auto *mu=(const double*)ptr[17];
        double density=par[14],stretch=par[15],bend=par[16],damping=par[17];
        for(int i=0;i<4;++i)q[i]=((V*)ptr[18])[i];
        Points reference(rest,rest+nv);
        std::unordered_map<long long,std::pair<int,double>> edges;
        for(int f=0;f<nf;++f){
            auto& t=faces[f];
            t.id=tri[f]; t.mu=mu[f];
            double area=t.init(rest,stretch);
            for(int i=0;i<3;++i){
                int a=t.id[i],b=t.id[(i+1)%3],c=t.id[(i+2)%3];
                mass[a]+=density*area/3.;
                if(rigid || !bend)continue;
                long long key=1LL*min(a,b)*nv+max(a,b);
                auto it=edges.emplace(key,std::make_pair(c,area));
                if(!it.second){
                    auto [d,other]=it.first->second;
                    check(d>=0 && d!=c,"nonmanifold or duplicate edge");
                    Hinge h{{a,b,c,d},3*bend*(rest[a]-rest[b]).squaredNorm()/(area+other),0.};
                    h.rest=h.angle(reference);
                    hinges.push_back(h);
                    it.first->second.first=-1;
                }
            }
        }
#ifdef DUO_MULTI
        init_bearing(ptr);
#endif
        for(int i=0;i<nv;++i){
            check(mass[i]>0,"unused FEM vertex");
#ifdef DUO_MULTI
            base[i]=body[i]-(owner[i]?rotor_center:center);
#else
            base[i]=body[i]-center;
#endif
            pred[i]=x0[i]+dt*exp(-dt*damping)*vout[i]+dt*dt*(gravity+loads[i]/mass[i]);
            if(pinned[i])pred[i]=targets[i];
#ifdef DUO_MULTI
            x[i]=map_point(q,owner[i],base[i]);
#else
            if(rigid)x[i]=q[0]+q[1]*base[i][0]+q[2]*base[i][1]+q[3]*base[i][2];
            else if(pinned[i])x[i]=targets[i];
#endif
        }
    }
    static double barrier(double gap,double dh,double k,double& slope,double& tangent){
        double a=gap-dh, b=a/gap, l=log(gap/dh);
        slope=-k*a*(2*l+b);
        tangent=-k*(2*l+4*b-b*b);
        return -k*a*a*l;
    }
    // Cloth self-contact: nonincident vertex-triangle and edge-edge pairs.
    // Four stencil weights map the local separation vector back to the shell.
    struct Self{
        using W=Eigen::Vector4d;
        int id[4];
        bool ee;
        V n;
        W w;
        double lag=0.;
        V interp(const Points& mesh,const W& weights)const{
            V y=zero;
            for(int j=0;j<4;++j)y+=mesh[id[j]]*weights[j];
            return y;
        }
        W closest_weights(const V& a,const V& b,const V& c,const V& d)const{
            if(!ee){
                V bc=closest(a,b,c,d);
                return W(1.,-bc[0],-bc[1],-bc[2]);
            }
            V u=b-a,v=d-c,p=a-c;
            double aa=u.dot(u),bb=u.dot(v),cc=v.dot(v),dd=u.dot(p),ff=v.dot(p);
            double det=aa*cc-bb*bb;
            double s=det>1e-14*aa*cc ? std::clamp((bb*ff-cc*dd)/det,0.,1.) : 0.;
            double t=(bb*s+ff)/cc;
            if(t<0.){t=0.;s=std::clamp(-dd/aa,0.,1.);}
            else if(t>1.){t=1.;s=std::clamp((bb-dd)/aa,0.,1.);}
            return W(1.-s,s,t-1.,-t);
        }
        W closest_weights(const Points& y)const{
            return closest_weights(y[id[0]],y[id[1]],y[id[2]],y[id[3]]);
        }
        double limit(const Points& y,const Points& d,double bound)const{
            constexpr double skin=1.e-10;
            if(!ee)return ccd(y[id[0]],d[id[0]],y,&d,{id[1],id[2],id[3]},skin,bound);
            // Conservative advancement of two moving segments using the
            // separating direction at the current pair of closest points.
            double t=0.;
            for(int i=0;i<32;++i){
                V a=y[id[0]]+t*d[id[0]],b=y[id[1]]+t*d[id[1]],
                  c=y[id[2]]+t*d[id[2]],e=y[id[3]]+t*d[id[3]];
                W weights=closest_weights(a,b,c,e);
                V v=weights[0]*a+weights[1]*b+weights[2]*c+weights[3]*e;
                double len=v.norm();
                if(len<=skin)break;
                v/=len;
                // Use both endpoint projections even for near-parallel edges.
                double gap=min(v.dot(a),v.dot(b))-max(v.dot(c),v.dot(e))-skin;
                double speed=max(v.dot(d[id[2]]),v.dot(d[id[3]]))
                            -min(v.dot(d[id[0]]),v.dot(d[id[1]]));
                if(speed<=0.)return bound;
                double step=max(0.,gap)/speed;
                if(t+step>bound)return bound;
                t+=step;
                if(step<1.e-7)break;
            }
            return min(bound,.9*t);
        }
    };
    vector<Self> self;
    vector<Box> extended;
    bool rebuild=false;
    double self_dhat,self_mu,self_pad;
    void self_filter(){
        self.clear();
        if(self_dhat<=0.)return;
        Tree tris,edges;
        vector<std::array<int,2>> lines;
        std::unordered_map<long long,bool> seen;
        double width=2*self_pad+self_dhat;
        for(auto& face:faces){
            Box tri;
            for(int j=0;j<3;++j){
                int a=face.id[j],b=face.id[(j+1)%3];
                tri.add(bounds[a].lo); tri.add(bounds[a].hi);
                if(a>b)std::swap(a,b);
                if(!seen.emplace(1LL*a*nv+b,true).second)continue;
                lines.push_back({a,b});
                Box box=bounds[a];
                box.add(bounds[b].lo); box.add(bounds[b].hi);
                edges.boxes.push_back(box);
            }
            tri.expand(width);
            tris.boxes.push_back(tri);
        }
        tris.init();edges.init();
        auto add=[&](Self s){
            s.w=s.closest_weights(x0);
            V d=s.interp(x0,s.w);
            double gap=d.norm();
            check(gap>1.e-10,"initially touching self-contact pair");
            s.n=d/gap;
            // Reject using a separating plane on the entire swept box of
            // each vertex, including the allowed Newton displacement margin.
            double lo=INFINITY,hi=-INFINITY;
            for(int j=0;j<4;j++){
                auto& box=bounds[s.id[j]];
                double mid=.5*s.n.dot(box.hi+box.lo);
                double rad=.5*s.n.cwiseAbs().dot(box.hi-box.lo);
                if(j<(s.ee?2:1))lo=min(lo,mid-rad);
                else hi=max(hi,mid+rad);
            }
            if(lo-hi>self_dhat+2*self_pad*s.n.cwiseAbs().sum())return;
            if(gap<self_dhat && self_mu>0.){
                double slope,tangent;
                barrier(gap,self_dhat,kappa,slope,tangent);
                s.lag=-self_mu*slope;
            }
            self.push_back(s);
        };
        for(int i=0;i<nv;++i)tris.query(bounds[i],[&](int k){
            auto [a,b,c]=faces[k].id;
            if(i!=a && i!=b && i!=c)add(Self{{i,a,b,c},false});
        });
        for(int i=0;i<int(lines.size());++i){
            auto [a,b]=lines[i];
            Box box=edges.boxes[i];box.expand(width);
            edges.query(box,[&](int j){
                if(j<=i)return;
                auto [c,d]=lines[j];
                if(a!=c && a!=d && b!=c && b!=d)add(Self{{a,b,c,d},true});
            });
        }
    }
    void self_assemble(const Self& s,const Self::W& w,const V& g,const M& H){
        for(int i=0;i<4;++i){
            sys.g[s.id[i]]+=w[i]*g;
            for(int j=0;j<4;++j)
                sys.block(s.id[i],s.id[j])+=w[i]*w[j]*H;
        }
    }
    int self_count=0;
    double self_min=INFINITY;
    double self_energy(const Points& y,bool deriv){
        double e=0.;
        if(deriv){self_count=0;self_min=INFINITY;}
        for(auto& s:self){
            Self::W w=s.closest_weights(y);
            V d=s.interp(y,w);
            double gap=d.norm();
            if(!(gap>1.e-10))return INFINITY;
            if(deriv)self_min=min(self_min,gap);
            if(gap<self_dhat){
                double slope,tangent;
                e+=barrier(gap,self_dhat,kappa,slope,tangent);
                if(deriv){
                    ++self_count;
                    V n=d/gap;
                    self_assemble(s,w,slope*n,min(1.e6*pm,tangent)*n*n.transpose());
                }
            }
            if(s.lag>0.){
                V rel=s.interp(y,s.w)-s.interp(x0,s.w);
                V t=rel-s.n.dot(rel)*s.n;
                double u=t.norm(),scale=u>=eps?1./u:(2.-u/eps)/eps;
                e+=s.lag*(u>=eps?u-eps/3.:u*u/eps*(1.-u/(3*eps)));
                if(deriv){
                    M h=s.lag*scale*(I-s.n*s.n.transpose());
                    if(u>1.e-20)h-=s.lag/(u*std::pow(max(u,eps),2))*t*t.transpose();
                    self_assemble(s,s.w,s.lag*scale*t,h);
                }
            }
        }
        return e;
    }
    void filter(double pad){
        Tree tree;
        mesh_excess=point_excess=0.;
        bounds.assign(nv,Box{});
        for(int i=0;i<nv;i++){
            bounds[i].add(x0[i]);
            bounds[i].add(x[i]);
            bounds[i].add(2*pred[i]-x0[i]);
            if(self_dhat>0. && std::isfinite(extended[i].lo[0])){
                bounds[i].add(extended[i].lo);
                bounds[i].add(extended[i].hi);
            }
        }
        for(const Face& f:faces){
            Box b;
            for(int i:f.id){
                b.add(bounds[i].lo); b.add(bounds[i].hi);
            }
            b.expand(pad+dh+r);
            tree.boxes.push_back(b);
        }
        tree.init();
        particles.clear();
        for(int i=0;i<np;++i){
            V goal=px[i]+dt*pv[i]+dt*dt*gravity;
            hout[i]=goal;
            fn[i]=ft[i]=vb[i]=zero;
            Box b;
            b.add(hat[i]); b.add(px[i]); b.add(2*goal-px[i]);
            Particle p;
            tree.query(b,[&](int f){
                Pairing pair;
                pair.face=f;
                auto& t=faces[f];
                auto& id=t.id;
                pair.w=closest(hat[i],x0[id[0]],x0[id[1]],x0[id[2]]);
                V d=hat[i]-interp(x0,id,pair.w);
                double gap=d.norm()-r;
                check(gap>0.,"infeasible xhat (particle intersects initial FEM surface)");
                pair.n=d/(gap+r);
                if(gap<dh && t.mu>0.){
                    double slope,hess;
                    barrier(gap,dh,kappa,slope,hess);
                    pair.lag=-t.mu*slope;
                }
                p.pairs.push_back(pair);
            });
            if(p.pairs.empty())continue;
            p.id=i; p.y=p.start=hat[i]; p.goal=goal; p.swept=b;
            p.links.reserve(6);
            particles.push_back(std::move(p));
        }
        // A prescribed displacement (pins or motor) changes the feasible set.
        // Transport only threatened initial guesses. Check the moving path.
        for(int j=0;j<nv;++j)dx[j]=x[j]-x0[j];
        self_filter();
        if(norm(dx)>1e-15)for(auto& s:self)
            check(s.limit(x0,dx,1.)==1.,"prescribed motion sweeps through cloth");
        if(norm(dx)>1e-15)for(auto& p:particles){
            V d=zero;
            for(int k=0;k<24;++k){
                bool safe=true;
                for(auto& a:p.pairs){
                    auto& id=faces[a.face].id;
                    if(ccd(p.start,d,x0,&dx,id,r,1.)==1.)continue;
                    safe=false;
                    V y=p.start+d;
                    V w=closest(y,x[id[0]],x[id[1]],x[id[2]]);
                    double gap=a.n.dot(y-interp(x,id,w))-r;
                    d+=max(-gap+.02*dh,.02*dh)*a.n;
                }
                if(safe)break;
                check(k<23,"infeasible prescribed motion, reduce the coupling time step");
            }
            p.y+=d;
            point_excess=max(point_excess,p.swept.excess(p.y));
        }
    }
    // Map a velocity at a point or barycentric sample to independent DOFs.
    struct Stencil{int n,id[4];double w[4];};
    Stencil stencil(const Indices& id,const V& w)const{
        Stencil s{};
        if(rigid){
            V v=interp(base,id,w);
            s={4,{0,1,2,3},{1.,v[0],v[1],v[2]}};
#ifdef DUO_MULTI
            if(owner[id[0]])for(int& j:s.id)j+=4;
#endif
        }else for(int i=0;i<3;++i)if(w[i]!=0. && !pinned[id[i]]){
            s.id[s.n]=id[i];s.w[s.n++]=w[i];
        }
        return s;
    }
    void assemble(Stencil s,const V& g,const M& H,Particle* p){
        for(int i=0;i<s.n;++i){
            int a=s.id[i];
            sys.g[a]+=s.w[i]*g;
            if(p)p->link(a,-s.w[i]*H);
            for(int j=0;j<s.n;++j)
                sys.block(a,s.id[j])+=s.w[i]*s.w[j]*H;
        }
    }
    double elastic(const Points& y,const Points& state,bool deriv){
        double e=0;
        for(int i=0;i<nv;++i)if(!pinned[i]){
            double k=mass[i]/(dt*dt);
            V d=y[i]-pred[i];
            e+=.5*k*d.squaredNorm();
            V g=k*d;
            M H=k*I;
            double gap=y[i].z()-floor_z;
            if(gap<=0)return INFINITY;
            if(gap<dh){
                double slope,hess;
                e+=barrier(gap,dh,max(kappa,k),slope,hess);
                g.z()+=slope;H(2,2)+=hess;
            }
            if(deriv)assemble(stencil({i,i,i},V(1,0,0)),g,H,nullptr);
        }
        if(rigid){
#ifdef DUO_MULTI
            e+=rotor_energy(state,deriv);
            e+=bearing_energy(state,deriv);
#endif
            M A;
            for(int i=0;i<3;++i)A.col(i)=state[i+1];
            M R=A.transpose()*A-I;
            e+=.5*K*R.squaredNorm();
            if(deriv)for(int i=0;i<3;++i){
                sys.g[i+1]+=2*K*A*R.col(i);
                for(int j=0;j<3;++j){
                    M block=A.col(j)*A.col(i).transpose();
                    if(i==j)block+=A*A.transpose();
                    sys.block(i+1,j+1)+=2*K*block;
                }
            }
        }else{
            for(auto& t:faces)e+=t.energy(y,deriv?&sys:nullptr);
            for(auto& b:hinges)e+=b.energy(y,deriv?&sys:nullptr);
            if(!self.empty())e+=self_energy(y,deriv);
        }
        return e;
    }
    // Normal barrier and IPC friction with lagged basis. Particle and surface
    // gradients are equal and opposite. The normal Hessian uses b'' grad d grad d^T.
    double evaluate(Particle& p,const V& y,const Points& mesh,bool deriv,bool coupled,Forces* out=nullptr){
        V g=pm*(y-p.goal);
        M H=pm*I;
        double e=.5*pm*(y-p.goal).squaredNorm();
        if(deriv)p.links.clear();
        for(auto& a:p.pairs){
            auto& id=faces[a.face].id;
            V w=closest(y,mesh[id[0]],mesh[id[1]],mesh[id[2]]);
            V d=y-interp(mesh,id,w);
            double gap=d.norm()-r;
            if(out)out->mingap=min(out->mingap,gap);
            if(!(gap>0.))return INFINITY;
            if(gap<dh){
                V n=d/(r+gap);
                double slope,tangent;
                e+=barrier(gap,dh,kappa,slope,tangent);
                V f=-slope*n;
                if(deriv){
                    // A just-activated contact can be orders of magnitude stiffer
                    // than inertia. Bound curvature in the linear model only:
                    // direct Schur subtraction would lose positive definiteness.
                    // The barrier value, derivatives, CCD and output forces remain exact.
                    M h=min(tangent,1.e6*pm)*n*n.transpose();
                    H+=h;g-=f;
                    if(coupled)assemble(stencil(id,w),f,h,&p);
                }
                if(out){
                    out->fn+=f;
                    out->contacts++;
                    for(int j=0;j<3;++j)forces[id[j]]-=w[j]*f;
                }
            }
            if(a.lag>0.){
                V rel=(y-p.start)-(interp(mesh,id,a.w)-interp(x0,id,a.w));
                V t=rel-a.n.dot(rel)*a.n;
                double s=t.norm();
                // C2-regularized norm, zero at the origin.
                double scale=s>=eps?1./s:(2.-s/eps)/eps;
                e+=a.lag*(s>=eps?s-eps/3.:s*s/eps*(1.-s/(3*eps)));
                V f=-a.lag*scale*t;
                if(deriv){
                    M h=a.lag*scale*(I-a.n*a.n.transpose());
                    if(s>1e-20)h-=a.lag/(s*std::pow(max(s,eps),2))*t*t.transpose();
                    H+=h;g-=f;
                    if(coupled)assemble(stencil(id,a.w),f,h,&p);
                }
                if(out){
                    double lambda=a.lag/faces[a.face].mu;
                    out->ft+=f;
                    out->weight+=lambda;
                    out->vb+=lambda*interp(mesh,id,a.w)/dt-lambda*interp(x0,id,a.w)/dt;
                    for(int j=0;j<3;++j)forces[id[j]]-=a.w[j]*f;
                }
            }
        }
        if(deriv){
            p.g=g;
            // Cofactor inverses are inaccurate for near-rank-one contacts.
            if(H.trace()>1.e3*pm)
                p.inv=H.ldlt().solve(I);
            else p.inv=H.inverse();
            if(coupled){
                for(auto& b:p.links){
                    M L=b.cross*p.inv;
                    sys.g[b.index]-=L*g;
                    for(auto& c:p.links)
                        sys.block(b.index,c.index).noalias()-=L*c.cross.transpose();
                }
            }
        }
        return e;
    }
    double limit(const Particle& p,const Points* d,double step,double safety=.9)const{
        for(auto& a:p.pairs)
            step=ccd(p.y,p.delta,x,d,faces[a.face].id,r,step,safety);
        return step;
    }
    // Stage 2. Each residual, CCD query and backtracking search is independent.
    int refine(Particle& p,double tol_v,int budget){
        for(int it=0;it<budget;++it){
            double e=evaluate(p,p.y,x,true,false);
            check(std::isfinite(e),"IPC barrier infeasible in particle search");
            p.delta=-p.inv*p.g;
            if(inf(p.delta)<dt*tol_v && inf(p.g)<pm*dt*tol_v){
                presidual=max(presidual,inf(p.g)/(pm*dt));
                return it;
            }
            double step=limit(p,nullptr,1.);
            while(step>1e-12){
                V y=p.y+step*p.delta;
                double next=evaluate(p,y,x,false,false);
                if(next<=e*(1+1e-13)){
                    p.y=y;
                    point_excess=max(point_excess,p.swept.excess(p.y));
                    break;
                }
                step*=.5;
            }
            if(step<=1e-12)break;
        }
        evaluate(p,p.y,x,true,false);
        presidual=max(presidual,inf(p.g)/(pm*dt));
        return budget;
    }
    // Stage 1. Assemble and solve the full coupled system in reduced form.
    void coupled(){
#ifdef DUO_MULTI
        bool retry=false;
#endif
        for(int it=0;it<maxiter;++it){
            sys.reset();
            double e=elastic(x,q,true);
#ifdef DUO_MULTI
            V balance=sys.g[0]+sys.g[4];
#endif
            for(auto& p:particles)e+=evaluate(p,p.y,x,true,true);
            check(std::isfinite(e),"infeasible Newton start");
            if(!rigid){
                for(int i=0;i<nv;++i){
                    if(pinned[i]){
                        sys.g[i]=zero;
                        for(auto& b:sys.rows[i])b.a.setZero();
                        sys.block(i,i)=I;
                    }else for(auto& b:sys.rows[i])if(pinned[b.col])b.a.setZero();
                }
            }
            cgs+=sys.solve(dq,rigid?1e-10:1e-3);
#ifdef DUO_MULTI
            for(int i=0;i<nv;++i)dx[i]=map_point(dq,owner[i],base[i]);
#else
            for(int i=0;i<nv;++i)
                dx[i]=rigid?V(dq[0]+dq[1]*base[i][0]+dq[2]*base[i][1]+dq[3]*base[i][2]):dq[i];
#endif
            residual=norm(dx)/dt;
            if(it>0 && residual<tol){
#ifdef DUO_MULTI
                if(impulse_tol<=0.)break;
                if(!retry && dt*(sys.g[0]+sys.g[4]).norm()<=impulse_tol){
                    if(impulse_check(balance))return;
                    // Refinement invalidates the linearization. Reassemble
                    // and take at least one Newton step before rechecking.
                    retry=true;
                    continue;
                }
#else
                break;
#endif
            }
#ifdef DUO_MULTI
            retry=false;
#endif
            double step=1.;
            for(int i=0;i<nv;++i)if(dx[i].z()<0)
                step=min(step,.9*(floor_z-x[i].z())/dx[i].z());
#ifdef DUO_MULTI
            step=bearing_ccd(q,dq,step);
#endif
            for(auto& s:self)step=s.limit(x,dx,step);
            for(auto& p:particles){
                V g=p.g;
                for(auto& b:p.links)g.noalias()+=b.cross.transpose()*dq[b.index];
                p.delta=-p.inv*g;
                step=limit(p,&dx,step);
            }
            // Prevent a single fast-impact particle from stalling the
            // whole search. A particle-only minimization is also descent.
            if(step<.2 && it%3==0){
                for(auto& p:particles)if(limit(p,&dx,1.)<.5)refine(p,tol*.2,6);
                ++cuts;
                continue;
            }
            Points state=q;
            while(step>1e-12){
                if(rigid)for(size_t j=0;j<state.size();++j)state[j]=q[j]+step*dq[j];
                for(int i=0;i<nv;++i)trial[i]=x[i]+step*dx[i];
                double next=elastic(trial,state,false);
                for(auto& p:particles)next+=evaluate(p,p.y+step*p.delta,trial,false,false);
                if(next<=e*(1+1e-13)+1e-26){
                    x.swap(trial);
                    q.swap(state);
                    for(int i=0;i<nv;++i){
                        double excess=bounds[i].excess(x[i]);
                        if(excess>self_pad){
                            // A pin release may move a few vertices much
                            // farther than the rest of the shell. Enlarge
                            // their own swept boxes on the next pass.
                            rebuild=true;
                            extended[i].add(x[i]);
                        }else mesh_excess=max(mesh_excess,excess);
                    }
                    for(auto& p:particles){
                        p.y+=step*p.delta;
                        point_excess=max(point_excess,p.swept.excess(p.y));
                    }
                    break;
                }
                step*=.5;
            }
            check(step>1e-12 || residual<tol,"Newton line search failed");
            ++iters;
        }
        presidual=0.;
        for(auto& p:particles)
            frozen=max(frozen,refine(p,min(.001,tol*.1),maxiter));
    }
    // If any iterate left the swept broad phase padding the omitted pairs
    // must be checked again. Rebuild conservatively with larger padding.
    void solve(V* state){
        auto seed=x, initial=q;
        double pad=max(1.5*r,dh);
        self_pad=self_dhat>0.?max(2*self_dhat,.3*r):INFINITY;
        if(self_dhat>0.)extended.resize(nv);
        for(int pass=0;pass<8;++pass){
            rebuild=false;
            x=seed;q=initial;
            filter(pad);
            coupled();
            if(mesh_excess+point_excess<=pad && !rebuild)break;
            pad=max(pad,1.2*(mesh_excess+point_excess));
            check(pass<7,"unable to bound IPC candidates");
        }
        std::fill(forces,forces+nv,zero);
        int contacts=0;
        double gap=INFINITY;
        V total=zero;
        for(auto& p:particles){
            Forces f;
            check(std::isfinite(evaluate(p,p.y,x,false,false,&f)),"IPC final position infeasible");
            fn[p.id]=f.fn; ft[p.id]=f.ft; hout[p.id]=p.y;
            if(f.weight>0)vb[p.id]=f.vb/f.weight;
            contacts+=f.contacts;
            gap=min(gap,f.mingap);
            total+=f.fn+f.ft;
        }
        // Net stationarity error on free DOFs. Include reaction forces
        // transmitted by pins and the floor to avoid classifying them as drift.
        sys.reset();
        elastic(x,q,true);
        V momentum=rigid?V(dt*sys.g[0]):zero;
#ifdef DUO_MULTI
        momentum+=dt*sys.g[4];
#endif
        for(int i=0;i<nv;++i){
            total+=forces[i];
            if(!pinned[i]){
                if(!rigid)momentum+=dt*sys.g[i];
                momentum-=dt*forces[i];
            }
            vout[i]=(x[i]-x0[i])/dt;
            xout[i]=x[i];
        }
#ifdef DUO_MULTI
        std::copy(q.begin(),q.begin()+4,state);
        std::copy(q.begin()+4,q.end(),rotor_state);
        report_bearing();
#else
        if(rigid)std::copy(q.begin(),q.end(),state);
#endif
        stats[0]=particles.size(); stats[1]=contacts;
        stats[2]=iters;stats[3]=cgs;stats[4]=frozen;stats[5]=cuts;
        stats[6]=residual;stats[7]=presidual;
        stats[8]=std::isfinite(gap)?gap:-1.;
        stats[9]=total.norm();stats[10]=momentum.norm();
        stats[11]=self_count;stats[12]=std::isfinite(self_min)?self_min:-1.;
        stats[13]=self.size();
    }
    void external(){
        self_dhat=0.;
        filter(0.);
        for(int i=0;i<np;++i)hout[i]=px[i];
        int count=0;
        for(auto& p:particles){
            p.delta=px[p.id]-p.start;
            double step=limit(p,nullptr,1.,.99999);
            if(step<1.)++count;
            hout[p.id]=p.start+step*p.delta;
        }
        stats[0]=count;
    }
};
} // namespace duo

extern "C" int fem_run(const int* size,const double* par,void** ptr,char* msg){
    try{
        duo::Solver solver(size,par,ptr);
        if(size[5]==1)solver.external();
        else solver.solve((duo::V*)ptr[18]);
        return 0;
    }catch(const std::exception& e){
        std::snprintf(msg,256,"%s",e.what());
        return 1;
    }
}
