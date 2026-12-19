// Exhaustive feasible subsets under the shared document header convention.
// No score-based pruning. Candidate indices are sorted by relevance.
#include <algorithm>
#include <cmath>
#include <cstdint>
struct Search {
 int n,cap,slots; const int *doc,*body,*header;
 const double *rel,*sim,*pen,*w;
 double gamma,lambda,threshold,exponent;
 double mass[64]={},cov[21][20]={},best=0;
 int seen[64]={}; unsigned bestmask=0; uint64_t count=0;
 double phi(double x) const {return x<=threshold?x:threshold+(std::pow(1+x-threshold,exponent)-1)/exponent;}
 void dfs(int start,int depth,int cost,unsigned mask,double utility){
  ++count;
  if(utility>best){best=utility;bestmask=mask;}
  if(depth==slots)return;
  for(int i=start;i<n;++i){
   int d=doc[i],c=cost+body[i]+(seen[d]?0:header[i]);
   if(c>cap)continue;
   double old=mass[d],newmass=old+std::max(0.,rel[i]),score=utility+phi(newmass)-phi(old);
   for(int j=0;j<i;++j)if(mask&(1u<<j))score-=lambda*pen[j*n+i];
   for(int k=0;k<n;++k){
    double prev=cov[depth][k],v=std::max(prev,sim[k*n+i]);
    cov[depth+1][k]=v; score+=gamma*w[k]*(v-prev);
   }
   mass[d]=newmass; ++seen[d];
   dfs(i+1,depth+1,c,mask|(1u<<i),score);
   mass[d]=old; --seen[d];
  }
 }
};
extern "C" double exhaustive(int n,int cap,int slots,const int *doc,const int *body,const int *header,const double *r,const double *sim,const double *pen,const double *w,double g,double l,double t,double b,uint64_t *out){
 Search s{n,cap,slots,doc,body,header,r,sim,pen,w,g,l,t,b};
 s.dfs(0,0,0,0,0);out[0]=s.bestmask;out[1]=s.count;return s.best;
}
