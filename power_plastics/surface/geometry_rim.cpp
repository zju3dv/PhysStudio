// Finite tank adapter for the numerical kernel. See the surface reconstruction notes in METHOD.md.
#include "geometry.cpp"

namespace {
struct Tank : Diagram {
    double rim=13.;
    using Diagram::Diagram;
    void seed(int samples,double radius){
        auto walls=planes;
        planes.resize(1);
        ghosts(samples,radius);
        planes=walls;
        auto invalid=[&](Vec p){
            if(p.y>=rim)return false;
            for(auto wall:planes)if(dot(wall.n,p)>wall.h)return true;
            return false;
        };
        x.erase(std::remove_if(x.begin()+n,x.end(),invalid),x.end());
        tree.reset(new Tree(x,x.size()));
    }
    void emit(int i,int id,const vector<Vec>& points){
        if(id==-4||(id>=0&&id<=i)||points.size()<3)return;
        auto& tris=cells[i].tris;
        Vec a=exported(x[i]+points[0]);
        for(size_t k=2;k<points.size();k++){
            Vec b=exported(x[i]+points[k-1]),c=exported(x[i]+points[k]);
            if(norm2(cross(b-a,c-a))>0)tris.push_back({a,b,c,id<n?id:-1});
        }
    }
    bool integrate(int i,Poly& p,bool mesh){
        auto& cell=cells[i];
        for(int k=0;k<p.count;k++){
            auto& f=p.faces[k];
            if(f.id==-3)return false;
            auto& a=f.points;
            Vec av={};
            for(size_t j=2;j<a.size();j++)av=av+cross(a[j-1]-a[0],a[j]-a[0])*.5;
            cell.volume+=dot(av,a[0])/3;
            double c=std::sqrt(norm2(av))*f.inv2d;
            cell.diag+=c;
            if(f.id>=0&&f.id<n)cell.edges.push_back({f.id,c});
            if(!mesh)continue;
            if(f.id!=-2){emit(i,f.id==-5?-2:f.id,a);continue;}
            // The vertical wall is a real boundary only below the rim.
            // Above it the two solids meet on an artificial partition.
            double cut=rim-x[i].y;
            vector<Vec> visible;
            Vec prev=a.back();
            for(Vec v:a){
                if((v.y<=cut)!=(prev.y<=cut))
                    visible.push_back(prev+(v-prev)*((cut-prev.y)/(v.y-prev.y)));
                if(v.y<=cut)visible.push_back(v);
                prev=v;
            }
            emit(i,-2,visible);
        }
        return true;
    }
    bool pieces(int i,Poly& p,bool mesh){
        auto& c=cells[i];
        double cut=rim-x[i].y;
        for(double size=1.8*r[i];size<=1000*r[i];size*=2.){
            c.volume=c.diag=0;
            c.edges.clear();c.tris.clear();
            p.box(size);
            p.clip(planes[0].n,planes[0].h-dot(planes[0].n,x[i]),-2);
            tree->intersect(0,0.,p,i,w);
            bool ok=true;
            // Disjoint partition by the FIRST violated side. Each exterior
            // piece is restricted to the region above the tank. Its bottom
            // face is the exposed lip. Internal cuts carry no weight derivative.
            for(size_t k=1;k<planes.size()&&p.count;k++){
                Vec normal=planes[k].n;
                double h=planes[k].h-dot(x[i],normal);
                double R=std::sqrt(p.radius2);
                if(h>=R)continue;
                if(cut<=-R)break;
                if(cut<R){
                    Poly outside=p;
                    outside.clip(normal*(-1.),-h,-4);
                    outside.clip({0,-1,0},-cut,-5);
                    for(int f=0;f<outside.count;f++){
                        int& id=outside.faces[f].id;
                        if(id==-2)id=-4;
                    }
                    if(!integrate(i,outside,mesh)){ok=false;break;}
                }
                p.clip(normal,h,-2);
            }
            if(ok&&integrate(i,p,mesh))return true;
        }
        return false;
    }
    double evaluate_parts(bool mesh=false){
        evaluations++;
        tree->update(w);
        int missed=0;
        #pragma omp parallel num_threads(threads) reduction(+:missed)
        {
            Poly p;
            #pragma omp for schedule(dynamic,24)
            for(int i=0;i<n;i++)if(!pieces(i,p,mesh))missed++;
        }
        if(missed)return 1.e100;
        double error=0;maxerr=0;
        for(int i=0;i<n;i++){
            double t=cells[i].volume-v[i];
            if(cells[i].volume<=1.e-10*v[i]||!std::isfinite(t))return 1.e100;
            error+=t*t;
            maxerr=std::max(maxerr,std::abs(t)/v[i]);
        }
        return std::sqrt(error);
    }
    void optimize(double tol){
        double err=evaluate_parts();
        for(int k=0;err>=1.e100;k++){
            if(k>16)throw std::runtime_error("Invalid initial tank diagram");
            for(auto& a:w)a*=.5;
            err=evaluate_parts();
        }
        for(;maxerr>tol&&iterations<40;iterations++){
            auto delta=step(),old=w;
            for(double alpha=1.;;alpha*=.5){
                if(alpha<1.e-10)throw std::runtime_error("Tank weight line search stalled");
                for(int i=0;i<n;i++)w[i]=old[i]+alpha*delta[i];
                double trial=evaluate_parts();
                if(trial<err*(1.-.05*alpha)){err=trial;break;}
            }
        }
        if(maxerr>tol||evaluate_parts(true)>=1.e100)throw std::runtime_error("Tank optimization failed");
    }
};
}
extern "C" void* tank_build(int count,const Vec* x,const double* v,const Plane* walls,
                           int threads,int samples,double radius,double tol,
                           double* volumes,int* stats,char* msg){
    try{
        std::unique_ptr<Tank> d(new Tank(count,x,v,7,walls,threads));
        d->seed(samples,radius);
        d->optimize(tol);
        int size=0;
        for(int i=0;i<count;i++){
            size+=d->cells[i].tris.size();
            volumes[i]=d->cells[i].volume;
        }
        stats[0]=size;stats[1]=d->x.size()-count;stats[2]=d->iterations;stats[3]=d->evaluations;
        return d.release();
    }catch(const std::exception& e){std::snprintf(msg,255,"%s",e.what());return nullptr;}
}
extern "C" void tank_release(Tank* p){delete p;}
