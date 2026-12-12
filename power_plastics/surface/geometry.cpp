// Volume-constrained power cells, after de Goes et al. (2015) and
// Power Plastics section 6.3. All construction is in double precision,
// including face integration. Output coordinates are converted at export.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
#include <stdexcept>
#include <cstdio>
#include <memory>

namespace {
using std::vector;
struct Vec {
    double x,y,z;
    double operator[](int i) const {return i==0?x:i==1?y:z;}
    Vec operator+(Vec b) const {return {x+b.x,y+b.y,z+b.z};}
    Vec operator-(Vec b) const {return {x-b.x,y-b.y,z-b.z};}
    Vec operator*(double k) const {return {k*x,k*y,k*z};}
};
double dot(Vec a,Vec b){return a.x*b.x+a.y*b.y+a.z*b.z;}
Vec cross(Vec a,Vec b){return {a.y*b.z-b.y*a.z,a.z*b.x-b.z*a.x,a.x*b.y-b.x*a.y};}
double norm2(Vec a){return dot(a,a);}
const Vec axes[]={{1,0,0},{0,1,0},{0,0,1}};
struct Plane { Vec n; double h; };
struct Face {
    vector<Vec> points;
    int id;      // bubble or ghost site, -2 on the wall, -3 temporary box
    double inv2d;
};
struct Poly {
    vector<Face> faces;
    vector<Vec> tmp, cap;
    int count=0,cuts=0;
    double radius2;
    Face& add(int id,double inv2d=0){
        if(count==(int)faces.size()) faces.emplace_back();
        Face& f=faces[count++];
        f.id=id; f.inv2d=inv2d; f.points.clear();
        return f;
    }
    void box(double s){
        count=0; cuts=0; radius2=3*s*s;
        for(int i=0;i<3;i++) for(double sign:{-1.,1.}){
            auto a=axes[i]*(s*sign), b=axes[(i+1)%3]*s, c=axes[(i+2)%3]*(s*sign);
            add(-3).points={a-b-c,a+b-c,a+b+c,a-b+c};
        }
    }
    // Clip a convex cell against the halfspace n.x <= h. The interpolation
    // order always goes from inside to outside on both adjacent faces.
    void clip(Vec n,double h,int id,double inv2d=0){
        bool cut=false;
        for(int k=0;k<count&&!cut;k++)
            for(Vec p:faces[k].points) if(dot(n,p)>h){cut=true;break;}
        if(!cut)return;
        cap.clear();
        for(int k=0;k<count;){
            auto& v=faces[k].points;
            // An untouched face needs no new polygon storage.
            auto inside=[&](Vec p){return dot(n,p)<=h;};
            auto first=std::find_if_not(v.begin(),v.end(),inside);
            if(first==v.end()){++k;continue;}
            tmp.clear();
            Vec a=v.back();
            double u=dot(n,a)-h;
            for(Vec b:v){
                double t=dot(n,b)-h;
                if((u>0)!=(t>0)){
                    Vec q=u<=0?a+(b-a)*(u/(u-t)):b+(a-b)*(t/(t-u));
                    tmp.push_back(q);
                    if(u<=0)cap.push_back(q);
                }
                if(t<=0)tmp.push_back(b);
                a=b; u=t;
            }
            tmp.swap(v);
            if(v.size()<3){
                --count;
                if(count!=k)std::swap(faces[k],faces[count]);
            }else ++k;
        }
        if(cap.size()>=3){
            Vec c={};
            for(Vec v:cap)c=c+v;
            c=c*(1./cap.size());
            Vec b=cross(n,axes[std::abs(n.x)<.8?0:1]),d=cross(n,b);
            std::sort(cap.begin(),cap.end(),[&](Vec a,Vec e){
                double ax=dot(a-c,b),ay=dot(a-c,d),ex=dot(e-c,b),ey=dot(e-c,d);
                bool f=ay>0||(ay==0&&ax>=0), g=ey>0||(ey==0&&ex>=0);
                if(f!=g)return f;
                if(ax*ey!=ay*ex)return ax*ey>ay*ex;
                return ax*ax+ay*ay<ex*ex+ey*ey;
            });
            auto& points=add(id,inv2d).points;
            for(Vec v:cap)if(points.empty()||norm2(points.back()-v)>1e-26)points.push_back(v);
            if(points.size()<3)count--;
        }
        // Clipping cannot increase the radius, so retaining a stale
        // bound between refreshes is conservative for tree traversal.
        if((++cuts%4)!=0)return;
        radius2=0;
        for(int k=0;k<count;k++)for(Vec v:faces[k].points)radius2=std::max(radius2,norm2(v));
    }
};

struct Node {
    Vec lo,hi;
    int start,end,l=-1,r=-1;
    double wmax;
    double dist2(Vec p)const{
        auto a=lo-p,b=p-hi;
        double x=std::max(0.,std::max(a.x,b.x)),y=std::max(0.,std::max(a.y,b.y)),z=std::max(0.,std::max(a.z,b.z));
        return x*x+y*y+z*z;
    }
};
struct Tree {
    const vector<Vec>& x;
    vector<Node> nodes;
    vector<int> order;
    Tree(const vector<Vec>& pos,int n):x(pos),order(n){
        std::iota(order.begin(),order.end(),0);
        make(0,n);
    }
    int make(int a,int b){
        Vec lo=x[order[a]],hi=lo;
        for(int i=a+1;i<b;i++){
            Vec p=x[order[i]];
            lo={std::min(p.x,lo.x),std::min(p.y,lo.y),std::min(p.z,lo.z)};
            hi={std::max(p.x,hi.x),std::max(p.y,hi.y),std::max(p.z,hi.z)};
        }
        int idx=nodes.size();
        nodes.push_back({lo,hi,a,b});
        if(b-a>10){
            Vec size=hi-lo;
            int k=size.y>size.x?1:0;
            if(size.z>size[k])k=2;
            int m=(a+b)/2;
            std::nth_element(order.begin()+a,order.begin()+m,order.begin()+b,
                             [&](int i,int j){return x[i][k]<x[j][k];});
            nodes[idx].l=make(a,m); nodes[idx].r=make(m,b);
        }
        return idx;
    }
    void update(const vector<double>& weights){
        for(auto it=nodes.rbegin();it!=nodes.rend();it++){
            auto& t=*it;
            if(t.l>=0)t.wmax=std::max(nodes[t.l].wmax,nodes[t.r].wmax);
            else{
                t.wmax=-1e100;
                for(int k=t.start;k<t.end;k++){
                    int j=order[k];
                    t.wmax=std::max(t.wmax,j<(int)weights.size()?weights[j]:0.);
                }
            }
        }
    }
    bool covered(Vec p,int i,const vector<double>& r2,int index=0)const{
        const auto& t=nodes[index];
        if(t.dist2(p)>t.wmax)return false;
        if(t.l>=0)return covered(p,i,r2,t.l)||covered(p,i,r2,t.r);
        for(int k=t.start;k<t.end;k++){
            int j=order[k];
            if(j!=i&&norm2(p-x[j])<r2[j])return true;
        }
        return false;
    }
    // For any vertex at distance <= R, the power difference is bounded
    // below by d² - 2dR + w_i - w_max. Prune only on the increasing branch.
    void intersect(int index,double d2,Poly& poly,int i,const vector<double>& w)const{
        auto& t=nodes[index];
        if(poly.count==0)return;
        double s=d2+w[i]-t.wmax;
        if(d2>=poly.radius2&&s>0&&s*s>4*d2*poly.radius2*(1+1e-12))return;
        Vec p=x[i];
        if(t.l>=0){
            double a=nodes[t.l].dist2(p),b=nodes[t.r].dist2(p);
            if(a<b){intersect(t.l,a,poly,i,w);intersect(t.r,b,poly,i,w);}
            else{intersect(t.r,b,poly,i,w);intersect(t.l,a,poly,i,w);}
            return;
        }
        for(int k=t.start;k<t.end&&poly.count;k++){
            int j=order[k];
            if(j==i)continue;
            Vec n=x[j]-p;
            double dd=norm2(n),h=.5*(dd+w[i]-(j<(int)w.size()?w[j]:0.));
            if(h>0&&h*h>dd*poly.radius2*(1+1e-12))continue;
            double inv=1./std::sqrt(dd);
            poly.clip(n*inv,h*inv,j,.5*inv);
        }
    }
};
struct Edge {int j; double coeff;};
struct Triangle {Vec a,b,c;int j;};
Vec exported(Vec p){return {float(p.x),float(p.y),float(p.z)};}
struct Cell {
    double volume,diag;
    vector<Edge> edges;
    vector<Triangle> tris;
};
struct Diagram {
    int n,threads;
    vector<Vec> x;
    vector<double> w,r,v;
    vector<Plane> planes;
    vector<Cell> cells;
    std::unique_ptr<Tree> tree;
    int evaluations=0,iterations=0;
    double maxerr=0;
    Diagram(int n,const Vec* pos,const double* vol,int m,const Plane* walls,int threads):
        n(n),threads(threads),x(pos,pos+n),w(n),r(n),v(vol,vol+n),planes(walls,walls+m),cells(n){
        for(int i=0;i<n;i++){
            r[i]=std::cbrt(.238732414637843*vol[i]);
            w[i]=.80*r[i]*r[i];
        }
    }
    void ghosts(int samples,double radius){
        Tree material(x,n);
        vector<double> r2(n);
        for(int i=0;i<n;i++)r2[i]=radius*radius*r[i]*r[i];
        material.update(r2);
        vector<Vec> dirs;
        for(int s=0;s<samples;s++){
            double z=1.-(2.*s+1.)/samples,xy=std::sqrt(1-z*z),a=s*2.399963229728653;
            dirs.push_back({xy*std::cos(a),z,xy*std::sin(a)});
        }
        vector<vector<Vec>> air(n);
        #pragma omp parallel for num_threads(threads) schedule(dynamic,64)
        for(int i=0;i<n;i++){
            for(Vec d:dirs){
                Vec p=x[i]+d*(r[i]*radius);
                if(material.covered(p,i,r2))continue;
                bool outside=false;
                for(auto b:planes)if(dot(p,b.n)>b.h){outside=true;break;}
                if(!outside)air[i].push_back(p);
            }
        }
        for(auto& list:air)x.insert(x.end(),list.begin(),list.end());
        tree.reset(new Tree(x,x.size()));
    }
    bool compute(int i,Poly& poly,bool mesh){
        Cell& c=cells[i];
        c.volume=c.diag=0;
        c.edges.clear();
        double size=1.8*r[i];
        for(int trial=0;;trial++,size*=2){
            if(trial>9)return false;
            poly.box(size);
            for(auto b:planes){
                double h=b.h-dot(b.n,x[i]);
                if(h<std::sqrt(poly.radius2))poly.clip(b.n,h,-2);
            }
            tree->intersect(0,0.,poly,i,w);
            bool bound=true;
            for(int k=0;k<poly.count;k++)if(poly.faces[k].id==-3){bound=false;break;}
            if(bound)break;
        }
        for(int k=0;k<poly.count;k++){
            auto& f=poly.faces[k];
            auto& pts=f.points;
            Vec a=pts[0],av={};
            for(int j=2;j<(int)pts.size();j++){
                Vec b=pts[j-1],d=pts[j];
                Vec area=cross(b-a,d-a)*.5;
                av=av+area;
                if(mesh&&(f.id<0||i<f.id)&&norm2(area)>1.e-28){
                    // Tiny facets can collapse to zero area in the exported precision.
                    Vec q=exported(x[i]+a),u=exported(x[i]+b),z=exported(x[i]+d);
                    if(norm2(cross(u-q,z-q))>0)c.tris.push_back({q,u,z,f.id<n?f.id:-1});
                }
            }
            c.volume+=dot(av,a)/3;
            double coeff=std::sqrt(norm2(av))*f.inv2d;
            c.diag+=coeff;
            if(f.id>=0&&f.id<n)c.edges.push_back({f.id,coeff});
        }
        return true;
    }
    double evaluate(bool mesh=false){
        evaluations++;
        tree->update(w);
        int unbounded=0;
        #pragma omp parallel num_threads(threads) reduction(+:unbounded)
        {
            Poly poly;
            #pragma omp for schedule(dynamic,24)
            for(int i=0;i<n;i++)if(!compute(i,poly,mesh))unbounded++;
        }
        if(unbounded)return 1.e100;
        double error=0;maxerr=0;
        for(int i=0;i<n;i++){
            double t=cells[i].volume-v[i];
            if(cells[i].volume<=1.e-10*v[i]||!std::isfinite(t))return 1.e100;
            error+=t*t;
            maxerr=std::max(maxerr,std::abs(t)/v[i]);
        }
        return std::sqrt(error);
    }
    // Jacobi-preconditioned conjugate gradients for the volume Jacobian.
    // Every internal face contributes A_ij/(2 |x_i-x_j|) to a Laplacian.
    // Air weights are fixed at zero, which anchors each free component.
    vector<double> step(){
        vector<double> delta(n),res(n),p(n),Ap(n);
        double rr=0;
        for(int i=0;i<n;i++){
            res[i]=v[i]-cells[i].volume;
            // Near extinction dV/dw vanishes. Linearizing cbrt(V) for
            // these cells avoids overshooting by several cell widths.
            if(cells[i].volume<.55*v[i]){
                double t=std::cbrt(cells[i].volume/v[i]);
                res[i]*=3*t*t/(1+t+t*t);
            }
            p[i]=res[i]/cells[i].diag;
            rr+=res[i]*p[i];
        }
        const double tol=rr*1.e-13;
        for(int k=0;k<250&&rr>tol;k++){
            double denom=0;
            for(int i=0;i<n;i++){
                double u=cells[i].diag*p[i];
                for(auto e:cells[i].edges)u-=e.coeff*p[e.j];
                Ap[i]=u;
                denom+=u*p[i];
            }
            double alpha=rr/denom,newrr=0;
            for(int i=0;i<n;i++){
                delta[i]+=alpha*p[i];
                res[i]-=alpha*Ap[i];
                newrr+=res[i]*res[i]/cells[i].diag;
            }
            double beta=newrr/rr;
            for(int i=0;i<n;i++)p[i]=res[i]/cells[i].diag+beta*p[i];
            rr=newrr;
        }
        return delta;
    }
    void solve(double tol,int limit){
        double err=evaluate();
        for(int k=0;err>=1.e100;k++){
            if(k>16)throw std::runtime_error("No bounded, nonempty initial power diagram");
            for(auto& a:w)a*=.5;
            err=evaluate();
        }
        for(;maxerr>tol&&iterations<limit;iterations++){
            auto delta=step(),old=w;
            double alpha=1.;
            for(;;alpha*=.5){
                if(alpha<1.e-10)throw std::runtime_error("Power cell line search stalled");
                for(int i=0;i<n;i++)w[i]=old[i]+alpha*delta[i];
                double trial=evaluate();
                if(trial<err*(1.-.05*alpha)){err=trial;break;}
            }
        }
        if(maxerr>tol||evaluate(true)>=1.e100)throw std::runtime_error("Power diagram did not converge");
    }
};
}
extern "C" void* build_diagram(int n,const Vec* x,const double* v,int m,const Plane* planes,
                               int threads,int samples,double radius,double tol,int limit,
                               double* weights,double* volumes,int* stats,char* msg){
    try{
        std::unique_ptr<Diagram> d(new Diagram(n,x,v,m,planes,threads));
        d->ghosts(samples,radius);
        d->solve(tol,limit);
        int count=0;
        for(int i=0;i<n;i++){
            count+=d->cells[i].tris.size();
            weights[i]=d->w[i]; volumes[i]=d->cells[i].volume;
        }
        stats[0]=count;stats[1]=d->x.size()-n;stats[2]=d->iterations;stats[3]=d->evaluations;
        return d.release();
    }catch(const std::exception& e){std::snprintf(msg,255,"%s",e.what());return nullptr;}
}
extern "C" void get_facets(Diagram* d,float* tri,int* owner,int* neighbor){
    for(int i=0;i<d->n;i++)for(auto& t:d->cells[i].tris){
        *owner++=i; *neighbor++=t.j;
        for(Vec p:{t.a,t.b,t.c}){*tri++=p.x;*tri++=p.y;*tri++=p.z;}
    }
}
extern "C" void release_diagram(Diagram* d){delete d;}
