// Full-batch Adam training of a 64-block tanh residual network.
// Arrays use float32, transposed storage for output weights.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
constexpr int L=64,N=64,H=64,D=2,P=5*H+2;
constexpr float invL=1.f/L,lr=0.00025f;
struct alignas(64) Row {float a0[H],a1[H],b[H],B0[H],B1[H],c[2];};
static Row w[L],g[L],mom[L],var[L];
static float h[L+1][N][2],phi[L][N][H],x[N][2],y[N],grad[N][2];
static void forward(){
 memcpy(h[0],x,sizeof(x));
 for(int k=0;k<L;k++){
 const Row &r=w[k];
 for(int i=0;i<N;i++){
 const float x0=h[k][i][0],x1=h[k][i][1];float s0=0,s1=0;
 #pragma omp simd
 for(int a=0;a<H;a++)phi[k][i][a]=std::tanh(r.a0[a]*x0+r.a1[a]*x1+r.b[a]);
 #pragma omp simd reduction(+:s0,s1)
 for(int a=0;a<H;a++){float z=phi[k][i][a];s0+=z*r.B0[a];s1+=z*r.B1[a];}
 h[k+1][i][0]=x0+invL*(s0+r.c[0]);h[k+1][i][1]=x1+invL*(s1+r.c[1]);
 }
 }
}
static void backward(){
 for(int i=0;i<N;i++){grad[i][0]=(h[L][i][0]-1.5f*y[i])/N;grad[i][1]=h[L][i][1]/N;}
 for(int k=L-1;k>=0;k--){
 const Row &r=w[k];Row &q=g[k];memset(&q,0,sizeof(q));
 for(int i=0;i<N;i++){
 const float x0=h[k][i][0],x1=h[k][i][1],d0=grad[i][0]*invL,d1=grad[i][1]*invL;
 float s0=0,s1=0;
 #pragma omp simd reduction(+:s0,s1)
 for(int a=0;a<H;a++){
 float z=phi[k][i][a],d=(d0*r.B0[a]+d1*r.B1[a])*(1-z*z);
 q.a0[a]+=x0*d;q.a1[a]+=x1*d;q.b[a]+=d;q.B0[a]+=z*d0;q.B1[a]+=z*d1;s0+=d*r.a0[a];s1+=d*r.a1[a];
 }
 q.c[0]+=d0;q.c[1]+=d1;grad[i][0]+=s0;grad[i][1]+=s1;
 }
 }
}
static void adam(float b1,float b2){
 const float alpha=lr*std::sqrt(b2)/b1,eps=1e-8f*std::sqrt(b2);
 for(int k=0;k<L;k++){
 float *r=(float*)&w[k],*a=(float*)&mom[k],*v=(float*)&var[k],*d=(float*)&g[k];
 #pragma omp simd
 for(int j=0;j<P;j++){a[j]=.9f*a[j]+.1f*d[j];v[j]=.999f*v[j]+.001f*d[j]*d[j];r[j]-=alpha*a[j]/(std::sqrt(v[j])+eps);}
 }
}
static void save(FILE *f,int n){fwrite(&n,sizeof(n),1,f);for(int k=0;k<L;k++)fwrite(&w[k],sizeof(float),P,f);fwrite(h,sizeof(float),(L+1)*N*2,f);fflush(f);}
int main(int argc,char **argv){int steps=argc>1?atoi(argv[1]):40000;
 FILE *in=fopen("initial.bin","rb");if(!in)return 1;
 if(fread(x,sizeof(float),N*2,in)!=N*2||fread(y,sizeof(float),N,in)!=N)return 2;
 for(int k=0;k<L;k++)if(fread(&w[k],sizeof(float),P,in)!=P)return 3;fclose(in);
 FILE *ck=fopen("checkpoints.bin","wb"),*log=fopen("training.csv","w");fprintf(log,"step,mse,accuracy,within_class_variance,quarter_variance_depth\n");
 double beta1=1,beta2=1;int first=-1;auto t0=std::chrono::steady_clock::now();
 for(int n=0;n<=steps;n++){
 forward();double loss=0;int correct=0;for(int i=0;i<N;i++){double d=h[L][i][0]-1.5*y[i];loss+=d*d+h[L][i][1]*h[L][i][1];correct+=(h[L][i][0]*y[i]>0);}loss/=2*N;
 bool firstNow=(first<0&&correct==N);if(firstNow){first=n;printf("FIRST PERFECT %d %.8g\n",n,loss);fflush(stdout);}
 bool sampled=n<=1200?n%4==0:n<=4000?n%20==0:n<=12000?n%80==0:n%250==0;
 if(sampled||firstNow||n==steps){save(ck,n);double vin=0,vout=0,depth=1;for(int k=0;k<=L;k++){double m[2][2]={{0}},ct[2]={0};for(int i=0;i<N;i++){int j=y[i]>0;ct[j]++;for(int a=0;a<2;a++)m[j][a]+=h[k][i][a];}for(int j=0;j<2;j++)for(int a=0;a<2;a++)m[j][a]/=ct[j];double vv=0;for(int i=0;i<N;i++){int j=y[i]>0;for(int a=0;a<2;a++){double d=h[k][i][a]-m[j][a];vv+=d*d/N;}}if(k==0)vin=vv;if(k==L)vout=vv;if(vv<vin*.25&&depth==1)depth=double(k)/L;}
 fprintf(log,"%d,%.12g,%.8f,%.12g,%.8f\n",n,loss,double(correct)/N,vout,depth);fflush(log);}
 if(n%2000==0||n==steps){printf("%d loss %.9g acc %d/%d wall %.2fs\n",n,loss,correct,N,std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count());fflush(stdout);}
 if(n==steps)break;backward();beta1*=.9;beta2*=.999;adam(float(1-beta1),float(1-beta2));
 }
 fclose(ck);fclose(log);return 0;
}
