// Hardware tracing of Laguerre films, refracting glass and smoothed liquid.
#include "image.h"
#include <optix_device.h>
extern "C" __constant__ Scene scene;
using V=float3;
#define D static __forceinline__ __device__
#define v make_float3
D V operator+(V a,V b){return v(a.x+b.x,a.y+b.y,a.z+b.z);}
D V operator-(V a,V b){return v(a.x-b.x,a.y-b.y,a.z-b.z);}
D V operator-(V a){return v(-a.x,-a.y,-a.z);}
D V operator*(V a,V b){return v(a.x*b.x,a.y*b.y,a.z*b.z);}
D V operator*(V a,float b){return v(a.x*b,a.y*b,a.z*b);}
D V operator*(float b,V a){return a*b;}
D V operator/(V a,float b){return a*(1.f/b);}
D float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
D V unit(V a){return a*rsqrtf(dot(a,a)+1.e-18f);}
D V cross(V a,V b){return v(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
D float sat(float a){return fminf(fmaxf(a,0.f),1.f);}
D V mix(V a,V b,float t){return a+(b-a)*t;}
D float sm(float a,float b,float x){float t=sat((x-a)/(b-a));return t*t*(3.f-2.f*t);}
D float sqr(float x){return x*x;}
D float bell(float a){return expf(-a*a);}
D V reflect(V d,V n){return d-2.f*dot(d,n)*n;}
D V gray(float a){return v(a,a,a);}
D V up(){return v(0,1,0);}
D unsigned hash(unsigned x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}
D float next(unsigned &s){s=hash(s+1551);return s*2.3283064e-10f;}
D float radius(V a){return sqrtf(a.x*a.x+a.z*a.z);}
D V scatter(V d,float b,unsigned &s){
    float theta=6.2831853f*next(s),r=b*sqrtf(-logf(fmaxf(1.e-6f,next(s))));
    V t=unit(cross(d,fabsf(d.y)>.95f?v(1,0,0):up()));
    return unit(d+r*(sinf(theta)*t+cosf(theta)*cross(t,d)));
}
D float fresnel(float cs,float eta){
    float a=1.f-eta*eta*(1.f-cs*cs);
    if(a<=0.f)return 1.f;
    float ct=sqrtf(a);
    return .5f*(sqr((eta*cs-ct)/(eta*cs+ct))+sqr((eta*ct-cs)/(eta*ct+cs)));
}
D float panel(V r,V axis,float w,float h,float tilt,float soft){
    V a=unit(axis),b=unit(cross(a,up())),c=cross(b,a);
    float x=dot(b,r),y=dot(c,r),z=dot(a,r);
    float u=(x+y*tilt),t=(y-x*tilt);
    return sm(-soft,soft,fminf(w*z-fabsf(u),h*z-fabsf(t)))*sat(z);
}
extern "C" __global__ void __closesthit__closest(){
    auto uv=optixGetTriangleBarycentrics();
    optixSetPayload_0(optixGetPrimitiveIndex());
    optixSetPayload_1(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_2(__float_as_uint(uv.x));
    optixSetPayload_3(__float_as_uint(uv.y));
}
extern "C" __global__ void __miss__background(){optixSetPayload_0(0xffffffffu);}
struct Hit{int mat; V x,gn,n;float t;};
D Hit trace(V o,V d,float time,float far=500.f){
    unsigned id=0,u=0,w=0,t=0;
    optixTrace(scene.handle,o,d,.00045f,far,time,255,OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0,id,t,u,w);
    Hit h={};
    if(id==0xffffffffu){h.mat=-1;h.t=far;return h;}
    h.mat=scene.material[id];h.t=__uint_as_float(t);h.x=o+h.t*d;
    V *f=scene.tri+id*3;
    h.gn=unit(cross(f[1]-f[0],f[2]-f[0]));
    h.n=h.gn;
    if(h.mat>0){
        V *p=scene.norm+id*3;
        V n=unit(p[0]+__uint_as_float(u)*(p[1]-p[0])+__uint_as_float(w)*(p[2]-p[0]));
        if(dot(n,n)>.1f){
            if(dot(h.gn,n)<0.f){if(h.mat==3)n=h.gn;else h.gn=-h.gn;}
            h.n=n;
        }
    }
    return h;
}


// Three studio setups. The two elevated strip boxes illuminate the cap silhouettes
// of the foam. Their luminance and widths vary continuously across the diffuser.
D V studio(V r, float gloss=0.f){
    float y=sm(-.39f,.4f,r.y);
    V a=v(.41f,.806f,1.19f),b=v(1.f,.52f,.174f);
    V L=v(.037f,.038f,.042f)+v(.129f,.117f,.106f)*y;
    if(scene.scene==2){
        L=L+v(.62f,.83f,1.f)*(29.f*panel(r,v(-.78f,.6f,-.64f),.24f,.081f,-.28f,.022f+gloss));
        L=L+v(1.f,.988f,.96f)*(88.f*panel(r,v(.56f,.54f,.83f),.146f,.156f,.2f,.025f+gloss));
        L=L+v(.97f,.98f,1.f)*(18.f*panel(r,v(.11f,.32f,-1.f),.49f,.15f,.21f,.035f+gloss));
        L=L+v(1.f,.676f,.389f)*(13.2f*panel(r,v(.85f,-.04f,-.42f),.24f,.25f,-.2f,.032f+gloss));
        L=L+v(.66f,.84f,1.f)*(4.f*panel(r,v(-.98f,-.27f,.07f),.21f,.55f,.1f,.06f+gloss));
    } else if(scene.scene==0){
        L=L+a*((11.5f-2.f*r.x)*panel(r,v(-.16f,.71f,-.86f),.94f,.25f,.17f,.022f+gloss));
        L=L+a*(6.45f*panel(r,v(-.97f,.16f,-.25f),.134f,.508f,-.16f,.048f+gloss));
        L=L+v(.64f,.83f,1.f)*(5.25f*panel(r,v(.58f,.84f,-.41f),.4f,.36f,.24f,.052f+gloss));
        L=L+b*(7.6f*panel(r,v(.92f,.18f,-.54f),.186f,.42f,-.18f,.042f+gloss));
        L=L+b*(4.2f*panel(r,v(-.48f,.12f,.96f),.195f,.235f,.16f,.021f+gloss));
        L=L+gray(1.55f*panel(r,v(.12f,.73f,.57f),.41f,.12f,-.31f,.038f+gloss));
    }else{
        L=L+a*(16.5f*panel(r,v(-.93f,.24f,-.39f),.295f,.131f,.14f,.026f+gloss));
        L=L+a*(9.7f*panel(r,v(-.55f,.44f,-.72f),.26f,.065f,.12f,.018f+gloss));
        L=L+b*(10.3f*panel(r,v(.87f,.29f,-.46f),.138f,.27f,.04f,.03f+gloss));
        L=L+gray(.82f*panel(r,v(-.12f,.62f,-.86f),.30f,.096f,-.13f,.036f+gloss));
        L=L+v(.91f,.93f,1.f)*(3.7f*panel(r,v(.39f,.5f,.82f),.32f,.069f,.21f,.053f+gloss));
        L=L+v(1.f,.78f,.48f)*(4.5f*panel(r,v(-.8f,.65f,.39f),.143f,.042f,.08f,.01f+gloss));
    }
    return L*scene.intensity;
}
D V floorLight(V p){
    float x=p.x,z=p.z;
    if(scene.scene==0) {
        float h=fmaxf(fabsf(x),.5f*fabsf(x)+.8660254f*fabsf(z));
        float contact=1.f-.43f*bell((h-12.f)/.94f)-.15f*bell((h-13.f)/4.2f);
        return v(.03f,.033f,.036f)*contact*(.84f+.33f*sm(17.f,-30.f,z)+.04f*sm(16.f,-21.f,x));
    }
    float r=radius(p);
    V L=v(.037f,.036f,.035f)+v(.023f,.039f,.059f)*bell((x+23.f)/14.f)
            +v(.034f,.024f,.015f)*bell((x-23.f)/17.f);
    float shadow=(.51f+.49f*sm(10.f,19.8f,r))*(1.f-.36f*bell((x-1.f)/14.f)*bell((z-4.f)/15.f));
    return L*shadow*(.79f+.55f*sm(21.f,-32.f,z));
}
D V back(V o,V d,bool indirect){
    if(scene.scene==2 && !indirect)
        return v(.040f,.0405f,.044f)*(.88f+.18f*sat(.71f+1.2f*d.x+1.23f*d.y));
    if(d.y>-.002f || scene.scene==2)return studio(d);
    V p=o+d*((-.62f-o.y)/d.y);
    return floorLight(p);
}
D V diffuse(Hit h,V d,unsigned &seed){
    V n=h.n;
    if(dot(n,d)>0.f)n=-n;
    V r=reflect(d,n);
    if(h.mat==5){
        float band=.23f+.56f*bell((n.x+.24f)/.65f)+.48f*bell((n.x+.87f)/.125f);
        return v(.066f,.068f,.074f)*band+v(.008f,.008f,.01f)+.0032f*studio(r,.22f);
    }
    float a=sat(dot(n,unit(v(-.85f,.62f,-.19f))));
    float b=sat(dot(n,unit(v(.91f,.44f,.03f))));
    if(h.mat==6){
        V sun=scatter(unit(v(.68f,.79f,-.48f)),.416f,seed);
        Hit block=trace(h.x+n*.01f,sun,0.f,12.f);
        float vis=block.mat==6?.04f:(block.mat<0?1.f:.88f);
        float k=sat(dot(n,sun));
        float side=sat(dot(n,unit(v(-.64f,.65f,.45f))));
        V fill=v(.069f,.096f,.172f)+v(.205f,.355f,.48f)*(.295f*side+.33f*a);
        V key=v(1.62f,1.68f,1.86f)*(vis*k)+v(.46f,.44f,.42f)*b;
        return fill+key+.003f*studio(r,.208f);
    }
    V albedo=v(.67f,.81f,.89f)*(.026f+.32f*a)+v(1.f,.92f,.82f)*(.023f+.261f*b);
    float fres=.028f+.11f*powf(1.f-sat(-dot(n,d)),5.f);
    return albedo*(.56f+.44f*sm(.5f,4.9f,h.x.y)) + fres*studio(r,.095f) + gray(.014f*sm(4.8f,5.39f,h.x.y));
}
D V bounce(V o,V r,unsigned &seed,float blur){
    // Test the main reflection against nearby props and the first film.
    // Integrate the remaining foam thickness with a short transmittance walk.
    float tr=1.f;
    V L=gray(0.f);
    for(int j=0;j<4;j++){
        Hit q=trace(o,r,.5f,36.f);
        if(q.mat<0)break;
        if(q.mat>=4)return L+tr*diffuse(q,r,seed);
        V n=q.n;
        if(q.mat==3)return L+tr*(v(.122f,.111f,.1f)+.029f*studio(reflect(r,n),.05f));
        if(q.mat==2){
            if(q.x.y<.04f)return L+tr*gray(.054f);
            tr*=.88f;
        }else{
            float f=fresnel(fabsf(dot(r,n)),.7502f);
            float s=2.f*f/(1.f+f);
            L=L+tr*(s*.57f*studio(reflect(r,n),blur+.03f)+v(.052f,.053f,.055f));
            tr*=.765f*(1.f-s);
        }
        o=q.x;
    }
    return L+tr*studio(r,blur);
}
D V filmLight(Hit h,V d,V r,int films,unsigned &seed){
    float upness=sm(-.15f,.65f,r.y);
    float age=float(films);
    float height=sm(.05f,12.f,h.x.y);
    float fog=.003f+age*.005f;
    V direct=films<3?bounce(h.x,r,seed,fog):studio(r,fog);
    float weight=expf(-age*.167f);
    V indirect=v(.193f,.192f,.202f)*(.245f+1.20f*height);
    if(scene.scene==1){
        indirect=v(.235f,.235f,.237f)*(.64f+.97f*sm(.5f,7.5f,h.x.y));
        if(h.mat==0)weight*=.58f;
    }else if(scene.scene==2){
        indirect=v(.168f,.175f,.207f)*(.47f+1.0f*height);
        if(h.mat==0)weight*=.23f;
    }
    return mix(indirect,direct,weight)*(.88f+.12f*upness);
}
D V path(V o,V d,unsigned &seed,float time){
    V L=gray(0.f),T=gray(1.f);
    bool wet=false,reflected=false;
    int films=0;
    for(int depth=0; depth<55; depth++){
        Hit h=trace(o,d,time);
        if(h.mat<0){
            V environment=back(o,d,reflected);
            if(scene.scene==0 && reflected)environment=v(.062f,.066f,.071f)+.004f*environment;
            return L+T*environment;
        }
        if(wet){
            float k=expf(-.062f*h.t);
            L=L+T*v( .139f,.14f,.144f)*(1.f-k);
            T=T*k;
        }
        if(h.mat>=4)return L+T*diffuse(h,d,seed);
        V n=h.n;
        if(scene.scene==0&&h.mat==1)n=unit(mix(n,h.gn,.295f));
        if(dot(n,d)>0)n=-n;
        V r=reflect(d,n);
        float cs=sat(-dot(d,n));
        if(h.mat<=1){
            // The two surfaces of a thin transparent film are incoherent.
            float f=fresnel(cs,.75019f);
            float reflectance=2.f*f/(1.f+f);
            float R=sat(reflectance*scene.film*(h.mat==1?1.f:.82f));
            V spec=filmLight(h,d,r,films,seed);
            if(scene.scene==0)spec=spec*(.48f+.475f*sm(.2f,12.f,h.x.y));
            V diffuseLight=v( .165f,.163f,.168f)*(.36f+1.24f*sm(.15f,12.f,h.x.y));
            if(scene.scene==1)diffuseLight=v(.265f,.263f,.266f)*(.54f+1.09f*sm(.35f,8.f,h.x.y));
            if(scene.scene==2)diffuseLight=v(.215f,.227f,.272f)*(.65f+.98f*sm(2.f,11.f,h.x.y));
            float a=scene.haze;
            L=L+T*(spec*R+diffuseLight*a*(1.f-R));
            T=T*((1.f-R)*(1.f-a));
            if(++films>38||T.y<.017f)return L+T*diffuseLight;
            o=h.x;
            if(scene.scene==2||scene.scene==1){
                float blur=scene.scene==2?.043f:.007f;
                d=scatter(d,blur*sqrtf(.1f+.9f*(1.f-cs)),seed);
            }
            continue;
        }
        bool inside=dot(h.gn,d)>0.f;
        float ior=h.mat==2?1.49f:1.333f;
        float eta=inside?ior:1.f/ior;
        if(dot(n,h.gn)*(inside?-1.f:1.f)<0.f){
            n=inside?-h.gn:h.gn;
            cs=sat(-dot(n,d));
            r=reflect(d,n);
        }
        float R=fresnel(cs,eta);
        float k=1.f-eta*eta*(1.f-cs*cs);
        o=h.x;
        if(k<=0.f){
            d=r;T=T*.955f;
            if(h.mat==2 && h.x.y<0.f){
                V edge=mix(v(.124f,.151f,.174f),v(.22f,.324f,.415f),sm(.25f,.97f,fabsf(h.gn.y)));
                L=L+T*edge*.28f;
                T=T*.72f;
            }
            reflected=true;
            continue;
        }
        V q=unit(eta*d+(eta*cs-sqrtf(k))*n);
        if(h.mat==2){
            // Trace through the glass and gather reflections from nearby foam.
            V E=bounce(o,r,seed,.034f);
            if(h.x.y<.05f) E=mix(gray(.05f),E,.004f);
            // Finite-thickness facets around the polished cut edges.
            if(h.x.y<-.47f&&fabsf(h.gn.y)>.35f&&fabsf(h.gn.y)<.95f)
                E=E+v(.16f,.34f,.44f);
            if(h.x.y>12.93f&&h.gn.y>.5f){
                E=studio(r,.085f)*.42f+v(.186f,.251f,.323f);
            }
            bool outer=h.x.x*h.gn.x+h.x.z*h.gn.z>0.f;
            if(h.x.y>.05f && h.x.y<12.94f){
                float facing=dot(r,unit(v(-o.x,0,-o.z)));
                if(facing>0.f) E=mix(v(.05f,.062f,.077f),E,.055f);
                else E=mix(v(.093f,.122f,.142f),E,.015f);
                if(!inside && !outer && films==0){
                    // Return light caught between opposed glass walls.
                    float e=sat(3.5f*(-r.y-.12f));
                    E=mix(E,bounce(o,r,seed,.12f)*.062f,e);
                }
            }else if(h.x.y>12.93f) E=E+v(.149f,.252f,.324f);
            else E=E+v(.16f,.206f,.239f);
            L=L+T*E*R; T=T*(1.f-R);
            if(inside)T=T*v(expf(-.25f*h.t),expf(-.203f*h.t),expf(-.171f*h.t));
            if(h.x.y<.1f && fabsf(h.gn.y)<.96f) {
                // Reflected kicker on the cast glass bevel.
                L=L+T*v(.068f,.099f,.117f)*(.56f+.44f*sm(.08f,.95f,cs));
            }
            float nearRim=sm(-.15f,2.7f,h.x.y);
            q=scatter(q,scene.roughness*(inside?.83f:.5f)*nearRim,seed);
        }else{
            V E=bounce(o,r,seed,.022f);
            if(!inside){
                float inlet=1.f-sm(2.25f,3.6f,radius(h.x));
                float top=sm(.15f,.65f,n.y)*sm(3.3f,6.1f,h.x.y);
                float lip=sm(10.f,14.f,radius(h.x));
                E=mix(E,.46f*E+v(.138f,.146f,.157f),.62f-inlet*.33f);
                E=mix(E,gray(.126f),top*(.57f-lip*.48f));
                E=E+v(.52f,.81f,1.15f)*(5.8f*panel(r,v(-.82f,.29f,.46f),.094f,.05f,.18f,.023f));
                E=E+v(1.f,.6f,.28f)*(7.2f*panel(r,v(.61f,.38f,.66f),.072f,.08f,-.23f,.017f));
                E=E+v(.68f,.854f,1.f)*8.6f*panel(r,v(-.94f,.3f,-.34f),.167f,.096f,-.14f,.016f);
                E=E+v(1.f,.987f,.88f)*(6.1f+10.f*inlet)*panel(r,v(.83f,-.57f,-.35f),.049f,.39f,.015f,.018f);
                E=E+v(.68f,.85f,1.f)*(5.2f+9.4f*inlet)*panel(r,v(-.76f,-.56f,-.53f),.036f,.25f,.02f,.016f);
                E=E+v(1.f,.79f,.53f)*7.6f*panel(r,v(.93f,.32f,-.38f),.071f,.118f,.094f,.019f);
            }
            if(inside)E=mix(gray(.138f),E,.53f);
            L=L+T*E*R;
            T=T*(1.f-R);
            wet=!inside;
            if(wet)q=scatter(q,.006f,seed);
        }
        d=q;
        if(T.y<.013f)break;
    }
    return L+T*gray(.135f);
}
extern "C" __global__ void __raygen__render(){
    auto i=optixGetLaunchIndex();
    int idx=i.y*scene.width+i.x;
    V c=scene.first?scene.out[idx]:gray(0.f);
    unsigned s=hash(idx+1);
    float u=next(s),w=next(s),a=next(s),b=next(s);
    for(int i0=0;i0<scene.samples;i0++){
        int k=i0+scene.first;
        unsigned seed=hash(s+137*k);
        float dx=fmodf(u+.754877666f*k,1.f),dy=fmodf(w+.569840291f*k,1.f);
        V ray=unit(scene.focal*scene.direction+scene.right*(i.x+dx-.5f*scene.width)+scene.up*(.5f*scene.height-i.y-dy));
        float focus=scene.scene==2?69.f:(scene.scene==0?79.f:89.f);
        float aperture=scene.scene==2?.24f:(scene.scene==0?.179f:.16f);
        float angle=6.2831853f*fmodf(a+k*.41421356f,1.f), rad=aperture*sqrtf(fmodf(b+k*.38196601f,1.f));
        V offset=rad*(scene.up*sinf(angle)+scene.right*cosf(angle));
        ray=unit(ray*(focus/dot(ray,scene.direction))-offset);
        c=c+path(scene.origin+offset,ray,seed,scene.scene==0?fmodf(w+k*.3281734f,1.f):0.f)/float(scene.total);
    }
    scene.out[idx]=c;
}
