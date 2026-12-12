// Optional members of duo::Solver. Included only for the two-affine-body
// build (-DDUO_MULTI). q[0:4] parameterizes the hull, q[4:8] the free rotor.
// The bearing lives in the hull material frame. Axial and radial gaps are
// measured in that frame, so a common world rotation leaves energy unchanged.
struct BearingSample {
    V u, v;                 // rotor-local rim points relative to rotor COM
    int side;               // -/+ collar, or zero for a bore edge
    V old_h, old_r, normal; // lagged friction stencil in material coordinates
    double lag=0.;
};
const int* owner;
V *rotor_state, rotor_center, axis_h, axis_r;
double *report;
double rotor_k, shaft_radius, half_length, end_gap, bearing_mu, bearing_dhat, bearing_k, impulse_tol;
Points previous;
vector<BearingSample> bearing;

static V map_point(const Points& s,int body,const V& p){
    int i=4*body;
    return s[i]+s[i+1]*p.x()+s[i+2]*p.y()+s[i+3]*p.z();
}
static M affine(const Points& s,int body){
    M A;
    for(int j=0;j<3;j++)A.col(j)=s[4*body+1+j];
    return A;
}
double rotor_energy(const Points& state,bool deriv){
    M A=affine(state,1),R=A.transpose()*A-I;
    if(deriv)for(int i=0;i<3;++i){
        sys.g[5+i]+=2*rotor_k*A*R.col(i);
        for(int j=0;j<3;++j){
            M b=A.col(j)*A.col(i).transpose();
            if(i==j)b+=A*A.transpose();
            sys.block(5+i,5+j)+=2*rotor_k*b;
        }
    }
    return .5*rotor_k*R.squaredNorm();
}

// The shaft cylinder must fit inside the projected bore polygon at BOTH
// ends of the sleeve. The polygon translates linearly between these sections
// in an affine body, so all intermediate sections satisfy the same halfspaces.
// For a collar we evaluate a circumscribed ring against the retaining plane.
// The sleeve and shaft are bearing proxies, independent of the water mesh.
struct Gap {
    double d;
    V h,r,grad;  // coincident material points and derivative wrt rotor translation
};
Gap bearing_gap(const Points& state,const M& inv,const BearingSample& s)const{
    V a=inv*(map_point(state,1,s.u)-state[0])-axis_h;
    if(s.side){
        V g=V(-s.side,0.,0.);
        return {half_length+end_gap-s.side*a.x(),a+axis_h,s.u,inv.transpose()*g};
    }
    V e=inv*(affine(state,1)*(s.v-s.u));
    double len2=e.y()*e.y()+e.z()*e.z();
    check(len2>1.e-24,"singular projected bearing edge");
    V g=V(0.,e.z(),-e.y())/sqrt(len2);
    double t=-(a.y()*e.y()+a.z()*e.z())/len2;
    // Envelope theorem: use the closest point on the projected supporting
    // line in the differential. Both sides then share one application point.
    return {g.dot(a)-shaft_radius,a+t*e+axis_h,s.u+t*(s.v-s.u),inv.transpose()*g};
}
void init_bearing(void** ptr){
    owner=(const int*)ptr[19];
    mass.assign((double*)ptr[20],(double*)ptr[20]+nv);
    rotor_state=(V*)ptr[21];
    const double* par=(const double*)ptr[22];
    report=(double*)ptr[23];
    rotor_center=Eigen::Map<const V>(par);
    V axis=Eigen::Map<const V>(par+3);
    axis_h=axis-center;
    axis_r=axis-rotor_center;
    rotor_k=par[6];
    shaft_radius=par[7];
    double bore=par[8];
    half_length=par[9];end_gap=par[10];
    bearing_mu=par[11];bearing_dhat=par[12];bearing_k=par[13];
    int sides=int(par[14]);
    double outer=par[15]/cos(M_PI/sides);
    impulse_tol=par[16];
    q.insert(q.end(),rotor_state,rotor_state+4);
    previous=q;
    sys=System(8);
    M inv=affine(q,0).inverse();
    for(int side:{-1,1}){
        auto ring=[&](int k,double radius)->V{
            double angle=2*M_PI*k/sides;
            return axis_r+V(side*half_length,radius*cos(angle),radius*sin(angle));
        };
        for(int k=0;k<sides;++k){
            bearing.push_back({ring(k,bore),ring(k+1,bore),0});
            bearing.push_back({ring(k,outer),zero,side});
        }
    }
    for(auto& s:bearing){
        auto g=bearing_gap(q,inv,s);
        check(g.d>0.,"shaft intersects initial bore or collar");
        if(g.d<bearing_dhat && bearing_mu>0.){
            double slope,tangent;
            barrier(g.d,bearing_dhat,bearing_k,slope,tangent);
            s.lag=-slope*bearing_mu*g.grad.norm();
            s.normal=g.grad.normalized();
            s.old_h=g.h;
            s.old_r=g.r;
        }
    }
}

V reaction_h,reaction_r,torque_h,torque_r;
double radial_gap,axial_gap,normal_load;
int bearing_count,ccd_hits=0;
void bearing_assemble(const Points& state,const V& h,const V& r,const V& g,const M& H){
    const double weights[]={-1.,-h[0],-h[1],-h[2],1.,r[0],r[1],r[2]};
    for(int i=0;i<8;++i){
        sys.g[i]+=weights[i]*g;
        for(int j=0;j<8;++j)sys.block(i,j)+=(weights[i]*weights[j])*H;
    }
    reaction_h+=g;
    reaction_r-=g;
    auto center=map_point(state,1,axis_r);
    torque_h+=(map_point(state,0,h)-center).cross(g);
    torque_r-=(map_point(state,1,r)-center).cross(g);
}
double bearing_energy(const Points& state,bool deriv){
    double E=0.;
    M inv=affine(state,0).inverse();
    if(deriv){
        reaction_h=reaction_r=torque_h=torque_r=zero;
        radial_gap=axial_gap=INFINITY;
        normal_load=0.;
        bearing_count=0;
    }
    for(auto& s:bearing){
        auto gap=bearing_gap(state,inv,s);
        if(!(gap.d>0.))return INFINITY;
        if(deriv){
            auto& least=s.side?axial_gap:radial_gap;
            least=min(least,gap.d);
        }
        if(gap.d<bearing_dhat){
            double slope,tangent;
            E+=barrier(gap.d,bearing_dhat,bearing_k,slope,tangent);
            if(deriv){
                normal_load-=slope*gap.grad.norm();
                ++bearing_count;
                bearing_assemble(state,gap.h,gap.r,slope*gap.grad,
                                 tangent*gap.grad*gap.grad.transpose());
            }
        }
        if(s.lag>0.){
            V slip=map_point(state,1,s.old_r)-map_point(state,0,s.old_h)
                  -map_point(previous,1,s.old_r)+map_point(previous,0,s.old_h);
            V t=slip-s.normal*s.normal.dot(slip);
            double u=t.norm(),scale=u>=eps?1./u:(2.-u/eps)/eps;
            E+=s.lag*(u>=eps?u-eps/3.:u*u/eps*(1.-u/(3*eps)));
            if(deriv){
                M h=s.lag*scale*(I-s.normal*s.normal.transpose());
                if(u>1.e-20)h-=s.lag/(u*std::pow(max(u,eps),2))*t*t.transpose();
                bearing_assemble(state,s.old_h,s.old_r,s.lag*scale*t,h);
            }
        }
    }
    return E;
}

// CCD certificate over the entire line search segment. After multiplying
// by the positive hull determinant, the radial condition is a cubic
// vector in a convex cone D > sqrt(Ey²+Ez²). Collar and orientation
// inequalities are scalar cubics. Their four Bernstein coefficients must
// all lie inside the corresponding cone. Halve the step until certified.
static V bernstein_inner(const V& f0,const V& f1,const V& f2,const V& f3){
    return (-5*f0+18*f1-9*f2+2*f3)/6.;
}
static bool inside_cone(const V& f){return f.x()>0. && f.x()*f.x()>f.y()*f.y()+f.z()*f.z();}
static bool certify(const V f[4]){
    return inside_cone(f[0]) && inside_cone(f[3])
        && inside_cone(bernstein_inner(f[0],f[1],f[2],f[3]))
        && inside_cone(bernstein_inner(f[3],f[2],f[1],f[0]));
}
bool bearing_safe(const Points& state,const Points& d,double step)const{
    Points sample[4];
    V a[4],b[4],c[4],origin[4],det[4],rot[4],f[4];
    for(int i=0;i<4;++i){
        auto& p=sample[i];
        for(int j=0;j<8;++j)p.push_back(state[j]+(i*step/3.)*d[j]);
        a[i]=p[1];b[i]=p[2];c[i]=p[3];
        origin[i]=map_point(p,0,axis_h);
        det[i]=V(a[i].dot(b[i].cross(c[i])),0.,0.);
        rot[i]=V(p[5].dot(p[6].cross(p[7])),0.,0.);
    }
    if(!certify(det)||!certify(rot))return false;
    for(auto& s:bearing){
        for(int i=0;i<4;++i){
            const auto& p=sample[i];
            V r=map_point(p,1,s.u)-origin[i];
            if(s.side){
                f[i]=V((half_length+end_gap)*det[i].x()-s.side*r.dot(b[i].cross(c[i])),0.,0.);
            }else{
                V e=affine(p,1)*(s.v-s.u);
                f[i]=V(a[i].dot(r.cross(e)),shaft_radius*a[i].dot(e.cross(c[i])),
                       shaft_radius*a[i].dot(b[i].cross(e)));
            }
        }
        if(!certify(f))return false;
    }
    return true;
}
double bearing_ccd(const Points& state,const Points& d,double step){
    while(step>1.e-12 && !bearing_safe(state,d,step)){step*=.5;++ccd_hits;}
    return step;
}
// The reduced translation gradient is only a prediction. Check the
// actual joint residual after solving the independent particle problems.
// At the final particle position g = pm*(y-goal) - fluid contact force.
bool impulse_check(V balance){
    presidual=0.;
    for(auto& p:particles){
        frozen=max(frozen,refine(p,min(.001,tol*.1),maxiter));
        balance+=pm*(p.y-p.goal)-p.g;
    }
    return dt*balance.norm()<=impulse_tol;
}
void report_bearing(){
    report[0]=radial_gap;report[1]=axial_gap;report[2]=normal_load;
    report[3]=bearing_count;report[4]=(reaction_h+reaction_r).norm();
    report[5]=ccd_hits;
    for(int i=0;i<3;++i){
        report[6+i]=reaction_r[i];report[9+i]=torque_r[i];
        report[12+i]=reaction_h[i];report[15+i]=torque_h[i];
    }
}
