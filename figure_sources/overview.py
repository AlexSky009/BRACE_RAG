"""Draw the passage trace and the paired comparison from numerical inputs."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
root=Path(__file__).parent
ink,sea,rust,blue,muted,pale='#19364B','#00756F','#B54B21','#4867A0','#50687A','#E2EAF0'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink})
def save(fig,name):
 for ext in ['pdf','png']:fig.savefig(root/(name+'.'+ext),dpi=600,metadata={'Title':name})
 plt.close(fig)
fig=plt.figure(figsize=(7.2,4.05))
a=fig.add_axes([0,0,1,1]);a.set(xlim=(0,100),ylim=(0,57));a.axis('off')
def txt(x,y,s,size=9,c=ink,w='normal',h='left'):a.text(x,y,s,fontsize=size,color=c,weight=w,ha=h,va='center')
def box(x,y,w,h,fc,ec='none'):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.7',fc=fc,ec=ec,lw=.8))
def arrow(x,z,y,c=muted):a.annotate('',(z,y),(x,y),arrowprops=dict(arrowstyle='-|>',color=c,lw=1.2,shrinkA=0,shrinkB=0))
txt(1,54.7,'(a)   Two facts needed for the benchmark answer',11,ink,'bold')
for x,t,s,w in [(1,'Passage 4  /  Film location','The Lord of the Rings',33),(39,'Shared entity','New Zealand',22),(66,'Passage 10  /  Treaty date','6 February 1840',33)]:
 box(x,42,w,9.8,'#E7F4F1' if x==39 else '#EDF2F6')
 txt(x+w/2,48.8,t,8.6,muted,'normal','center');txt(x+w/2,44.9,s,9.4,ink,'bold','center')
arrow(34.4,38.6,46.8);arrow(61.4,65.6,46.8)
txt(1,38.6,'(b)   Which passages reach the generator?',11,ink,'bold')
txt(99,38.6,'MuSiQue   /   12 passages',8.8,muted,'normal','right')
for x,t in [(1,'Method'),(21,'Passage index'),(68,'Tokens'),(79,'Model output')]:txt(x,34.1,t,8.7,muted,'bold')
for j in range(12):
 x=21+3.72*j
 txt(x+1.5,30.4,str(j),8.4,ink,'bold' if j in [4,10] else 'normal','center')
 for i,y in enumerate([25.5,19.6]):
  hit=not i or j in [2,4,6,9];gold=j in [4,10]
  box(x,y-2,3.08,4,sea if hit and gold else blue if hit else '#FCEDE6' if gold else '#F2F5F7',rust if gold and not hit else 'none')
  if not hit and gold:txt(x+1.54,y,'×',11,rust,'bold','center')
for y,m,n,t in [(25.5,'Full pool','2143','6 February 1840'),(19.6,'BRACE-RAG','444','no_date_given')]:
 txt(1,y,m,9,ink,'bold');txt(72,y,n,9.5,ink,'bold','center');txt(79,y,t,8.7,sea if y>20 else rust)
for x,c,t in [(1,sea,'Support retained'),(26,blue,'Other retained'),(49,'#E6EBEF','Other omitted'),(72,rust,'Support omitted')]:
 box(x,13.3,2,2,c);txt(x+3,14.3,t,8.4)
box(1,.6,98,10.3,'#EDF3F5')
for x,t,s in [(3,'Score units','Entity links + relevance'),(38,'Select 8 units','Soft target of 443 tokens'),(73,'Render by source','4 passages retained')]:
 txt(x,7.7,t,9,ink,'bold');txt(x,3.8,s,8.6,muted)
arrow(31,36,6);arrow(66,71,6)
save(fig,'pipeline')
r=json.loads((root/'comparisons.json').read_text())
fig,axs=plt.subplots(1,3,figsize=(7.4,2.95),gridspec_kw={'width_ratios':[1.14,1,1]})
fig.subplots_adjust(left=.18,right=.98,wspace=.13,top=.83,bottom=.23)
for j,(ax,k,t,col) in enumerate(zip(axs,['B10','MMR','Rank'],['(a)   Entity ranking','(b)   Shared MMR','(c)   Rank only'],[blue,sea,rust])):
 ax.set_title(t,fontsize=9.6,loc='left',weight='bold',pad=9)
 ax.axvline(0,c=muted,lw=.8,ls='--');ax.axhspan(3.49,4.51,fc='#EAF0F5')
 for i,d in enumerate(list(r)[1:]+['All']):
  z=r[d][k];lo,hi=z['ci'];x=z['delta']
  ax.plot([lo,hi],[i,i],c=col,lw=1.5);ax.plot([lo,hi],[i,i],'|',c=col,ms=5)
  ax.plot(x,i,'D' if i==4 else 'o',ms=5.3,c=col,mec='white',mew=.5)
  ax.text(x,i-.19,f'{x:+.2f}'.replace('-','\u2212'),fontsize=8.2,ha='center',color=col,weight='bold')
 ax.set(ylim=(4.5,-.64),xlim=(-8,12),xticks=[-5,0,5,10],yticks=range(5),yticklabels=['HotpotQA','2WikiMultiHopQA','MuSiQue','TriviaQA','Pooled'] if j==0 else ['']*5)
 ax.spines[:].set_visible(False);ax.tick_params(length=0,labelsize=8.6);ax.set_axisbelow(True);ax.grid(axis='y',color=pale,lw=.6)
fig.text(.58,.058,'BRACE-RAG minus comparator  (F1 percentage points)',ha='center',fontsize=9.6)
save(fig,'comparisons')
