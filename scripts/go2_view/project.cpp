#include <algorithm>
#include <cmath>
#include <vector>
#include <cstring>
extern "C" void project(int n,float f,const float* xyz,const float* emb,const float* o,const float* R,float* feat){
 constexpr int N=128*72;
 float nearZ[N],old[N];
 for(int i=0;i<N;i++){nearZ[i]=1e20f;old[i]=feat[10*i+8]*.91f;}
 struct P{int j,i;float z;};
 std::vector<P> p;p.reserve(n);
 for(int i=0;i<n;i++){
 float x=xyz[3*i]-o[0],y=xyz[3*i+1]-o[1],z=xyz[3*i+2]-o[2];
 float d=x*R[2]+y*R[5]+z*R[8];if(!(d>.18f))continue;
 float u=(x*R[0]+y*R[3]+z*R[6])*(f/d)+36,v=(x*R[1]+y*R[4]+z*R[7])*(f/d)+64-.16f*f;
 if(!(u>=0&&u<72&&v>=0&&v<128))continue;
 int j=int(v)*72+int(u);nearZ[j]=std::min(nearZ[j],d);p.push_back({j,i,d});
 }
 for(auto a:p){
 if(a.z>nearZ[a.j]+.015f)continue;
 float val=std::min(.999f,.65f/a.z);if(val<old[a.j])continue;
 float* q=feat+a.j*10;std::memcpy(q,emb+a.i*8,32);q[8]=val;q[9]=1;
 }
}
extern "C" void depthwarp(const float* ray,const float* z,const unsigned char* valid,const float* D,const float* K,float* inv){
 for(int i=0;i<9216;i++){
  if(!valid[i])continue;
  float x=ray[3*i]*z[i]-D[3],y=ray[3*i+1]*z[i]-D[7],a=z[i]-D[11];
  float w=x*D[2]+y*D[6]+a*D[10];if(!(w>.18f))continue;
  float u=(x*D[0]+y*D[4]+a*D[8])*K[0]/w+K[2]+.5f;
  float v=(x*D[1]+y*D[5]+a*D[9])*K[4]/w+K[5]+.5f;
  if(!(u>=0&&u<288&&v>=0&&v<512))continue;
  int j=int(v/4)*72+int(u/4);inv[j]=std::max(inv[j],1.f/w);
 }
}
extern "C" void detail(float* out,const unsigned char* bg,const float* low,const float* prior,float* gray){
 for(int i=0;i<288*512;i++){
  float *p=out+i*3;
  float d=bg[3*i]-low[i];
  float hf=std::clamp(d,-42.f,42.f)*(.90f+.21f*std::min(1.f,std::abs(d)/14.f));
  float val=p[0]*.299f+p[1]*.587f+p[2]*.114f+hf;
  float delta=prior?prior[i]-val:0.f;
  float corr=.40f*delta/(1.f+delta*delta/225.f);
  gray[i]=val+corr;
  for(int c=0;c<3;c++)p[c]+=hf+corr;
 }
}
extern "C" int grid81(int n,int age,float focal,const float *p,const float *loc,const float *axes,const float *origin,const float *rot,const float* prob,const unsigned char* cls,float *xyz,int *ids,float *fg,unsigned char *cl,unsigned char *views,float* low,float* high){
 unsigned char seen[9216]={};
 int m=0;
 for(int i=0;i<n;i+=4){
  const float *q=p+i*3;
  float x=q[0]-loc[0],y=q[1]-loc[1],z=q[2]-loc[2];
  float X=x*axes[0]+y*axes[3]+z*axes[6],Y=x*axes[1]+y*axes[4]+z*axes[7],Z=x*axes[2]+y*axes[5]+z*axes[8];
  int a=std::floor(X/.095f+48),b=std::floor(Y/.095f+20);
  if(!(a>=0&&a<96&&b>=0&&b<96&&Z>-1.4f&&Z<1.5f))continue;
  int k=b*96+a;ids[m]=k;
  if(!seen[k]){views[k]++;seen[k]=1;}
  low[k]=std::min(low[k],Z);high[k]=std::max(high[k],Z);
  xyz[3*m]=X;xyz[3*m+1]=Y;xyz[3*m+2]=Z;
  x=q[0]-origin[0];y=q[1]-origin[1];z=q[2]-origin[2];
  float d=x*rot[2]+y*rot[5]+z*rot[8];
  float scale=focal/std::max(.1f,d);
  int u=int((x*rot[0]+y*rot[3]+z*rot[6])*scale+36);
  int v=int((x*rot[1]+y*rot[4]+z*rot[7])*scale+64-.16f*focal);
  bool ok=d>.1f&&u>=0&&u<72&&v>=0&&v<128;
  fg[m]=ok?prob[v*72+u]:0;cl[m]=ok?cls[v*72+u]:0;m++;
 }
 return m;
}
