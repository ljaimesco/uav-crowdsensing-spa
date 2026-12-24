/* Flies delivery routes with a 6-DOF quadrotor in MuJoCo.
   usage: fly quad.xml dt CdA < flights > results   (binary doubles)
   in : ox oy px py dx dy detour hover wx wy gust seed      (12 per flight)
   out: t_sample t_end E_end max_cross_track mean_cruise_power ok  (6 per flight) */
#include <mujoco/mujoco.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define RHO 1.225
static const double M=4, G=9.81, V=15, A=3, AREA=4*M_PI*.19*.19, P0=132, PI=268, UTIP=120;
static unsigned long long s;
static double uni(void){ s^=s<<13; s^=s>>7; s^=s<<17; return (s>>11)*(1.0/9007199254740992.0); }
static double gauss(void){ return sqrt(-2*log(1-uni()))*cos(2*M_PI*uni()); }
/* electric power of a rotary-wing UAV (Zeng, Xu, Zhang, IEEE TWC 2019), with the thrust-to-weight ratio of each instant */
static double power(double T,double va,double CdA){
  double v0=sqrt(M*G/(2*RHO*AREA)), k=T/(M*G), q=va*va/(2*v0*v0);
  return P0*(1+3*va*va/(UTIP*UTIP)) + PI*k*sqrt(fmax(sqrt(k*k+q*q)-q,0)) + .5*RHO*CdA*va*va*va; }
static void prof(double L,double t,double*x,double*v,double*a){
  double vm=fmin(V,sqrt(A*L)), ta=vm/A, tc=(L-vm*ta)/fmax(vm,1e-9), T=2*ta+tc;
  if(t<ta){*a=A;*v=A*t;*x=.5*A*t*t;} else if(t<ta+tc){*a=0;*v=vm;*x=.5*vm*ta+vm*(t-ta);}
  else if(t<T){double r=T-t;*a=-A;*v=A*r;*x=L-.5*A*r*r;} else {*a=0;*v=0;*x=L;} }
int main(int c,char**w){
  char err[500]; mjModel*m=mj_loadXML(w[1],0,err,500); if(!m){fprintf(stderr,"%s\n",err);return 1;}
  double dt=atof(w[2]),CdA=atof(w[3]); m->opt.timestep=dt; mjData*d=mj_makeData(m); double f[12];
  while(fread(f,8,12,stdin)==12){
    mj_resetData(m,d); double P[3][2]={{f[0],f[1]},{f[2],f[3]},{f[4],f[5]}}; if(f[6]<.5){P[1][0]=f[4];P[1][1]=f[5];}
    int nseg=f[6]>.5?2:1, seg=0; s=(unsigned long long)f[11]*0x9E3779B97F4A7C15ULL+88172645463325252ULL; for(int i=0;i<9;i++)uni();
    d->qpos[0]=f[0]; d->qpos[1]=f[1]; d->qpos[2]=20; d->qpos[3]=1; for(int i=0;i<4;i++) d->act[i]=d->ctrl[i]=M*G/4;
    double t=0,ts=0,E=0,tsamp=-1,hov=-1,I[3]={0,0,0},g[2]={f[10]*gauss(),f[10]*gauss()},dev=0,pc=0;int nc=0,ok=1;
    double al=exp(-dt/5.),sg=f[10]*sqrt(1-al*al);
    for(;;){
      double*p=d->qpos,*v=d->qvel,R[9]; mju_quat2Mat(R,d->qpos+3);
      double*S=P[seg],*Q=P[seg+1],ex=Q[0]-S[0],ey=Q[1]-S[1],L=hypot(ex,ey),x,vr,ar; if(L>1e-9){ex/=L;ey/=L;}
      prof(L,ts,&x,&vr,&ar);
      double e[3]={S[0]+ex*x-p[0],S[1]+ey*x-p[1],20-p[2]}, ev[3]={ex*vr-v[0],ey*vr-v[1],-v[2]}, F[3], sp=mju_norm3(v);
      dev=fmax(dev,fabs(-e[0]*ey+e[1]*ex));
      if(hov<0 && hypot(Q[0]-p[0],Q[1]-p[1])<1 && sp<.5){ if(seg==nseg-1) break; hov=0; tsamp=t; }
      if(hov>=0){ hov+=dt; if(hov>=f[7]){ hov=-1; seg++; ts=0; continue; } }
      for(int i=0;i<3;i++){ I[i]+=e[i]*dt; I[i]=fmax(-4,fmin(4,I[i]));
        double ff=(i==0?ex*ar:i==1?ey*ar:0)+.5*RHO*CdA*sp*v[i]/M; F[i]=M*(ff+1.5*e[i]+2.2*ev[i]+.3*I[i]); }
      F[2]+=M*G; double h=hypot(F[0],F[1]),mx=.7*F[2]; if(h>mx){F[0]*=mx/h;F[1]*=mx/h;}
      double z[3],y[3],xb[3]={1,0,0},Rd[9],n=mju_norm3(F); for(int i=0;i<3;i++)z[i]=F[i]/n;
      mju_cross(y,z,xb); mju_normalize3(y); mju_cross(xb,y,z); for(int i=0;i<3;i++){Rd[3*i]=xb[i];Rd[3*i+1]=y[i];Rd[3*i+2]=z[i];}
      double X[9],eR[3]; mju_mulMatTMat(X,Rd,R,3,3,3); eR[0]=.5*(X[7]-X[5]);eR[1]=.5*(X[2]-X[6]);eR[2]=.5*(X[3]-X[1]);
      double T=F[0]*R[2]+F[1]*R[5]+F[2]*R[8], J[3]={.08,.08,.14}, tq[3];
      for(int i=0;i<3;i++) tq[i]=-J[i]*((i==2?9:64)*eR[i]+(i==2?6:14)*v[3+i]);
      double q=.25,km=.016,sx[4]={1,-1,-1,1},sy[4]={1,1,-1,-1},sz[4]={1,-1,1,-1};
      for(int i=0;i<4;i++) d->ctrl[i]=.25*(T+sy[i]*tq[0]/q-sx[i]*tq[1]/q+sz[i]*tq[2]/km);
      g[0]=al*g[0]+sg*gauss(); g[1]=al*g[1]+sg*gauss();
      double va[3]={v[0]-f[8]-g[0],v[1]-f[9]-g[1],v[2]},vn=mju_norm3(va),th=0; for(int i=0;i<4;i++)th+=d->act[i];
      for(int i=0;i<3;i++) d->xfrc_applied[6+i]=-.5*RHO*CdA*vn*va[i];
      double pw=power(th,vn,CdA); E+=pw*dt/3600; if(ar==0&&vr>14.99&&ts>8){pc+=pw;nc++;}
      mj_step(m,d); t+=dt; ts+=dt; if(t>900||p[2]<5||!isfinite(p[0])){ok=0;break;}
    }
    double o[6]={tsamp,t,E,dev,nc?pc/nc:0,ok}; fwrite(o,8,6,stdout);
  } return 0; }
