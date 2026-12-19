"""Regenerate all seven vector figures from the supplied numerical inputs."""
import json, os, subprocess
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np

os.chdir(Path(__file__).resolve().parent)
os.environ.setdefault('SOURCE_DATE_EPOCH','1797134400')
import runpy
runpy.run_path('overview.py')
data=json.loads(Path('data.json').read_text())
ds=['hotpotqa','2wikimultihopqa','musique','triviaqa']
names=['HotpotQA','2WikiMultiHopQA','MuSiQue','TriviaQA']
ink,teal,red,gray,pale='#19364B','#006D70','#B74D21','#536989','#DCE6EB'
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,
 'axes.spines.right':False,'axes.edgecolor':'#8DA1AE','axes.labelcolor':ink,
 'xtick.color':ink,'ytick.color':ink,'text.color':ink,'axes.linewidth':.65,
 'axes.titlepad':8,'xtick.major.size':2.8,'ytick.major.size':2.8})
def save(fig,name):
    fig.savefig(name+'.pdf',metadata={'CreationDate':None,'Title':name})
    fig.savefig(name+'.png',dpi=600)
    plt.close(fig)
def panel(ax,title):
    ax.set_title(title,weight='bold',loc='left')
def lines(ax,axis='y'):
    ax.grid(axis=axis,color='#DFE7EB',lw=.6)
    ax.set_axisbelow(True)

# Figure 3. The widths are normalized within rows; panel b labels are counts.
info=data['coverage']
fig,(ax,g)=plt.subplots(1,2,figsize=(7,2.65),layout='constrained',width_ratios=[1.1,1])
for j,key in enumerate(ds[:3]):
    n,other=info[key]
    assert n[0]+other[0]==400
    k=100*n[0]/400
    ax.barh(j,100,height=.51,color=pale)
    ax.barh(j,k,height=.51,color=teal)
    ax.text(k-2,j,f'{k:.2f}%',ha='right',va='center',color='white',weight='bold',fontsize=8)
ax.set_yticks(range(3),['HotpotQA','2WikiMultiHopQA','MuSiQue'])
ax.set_xlabel('All annotated passages covered (%)')
panel(ax,'(a)   Source coverage')
for j,(n,em) in enumerate(info['all']):
    assert [n,em]==[sum(info[k][j][i] for k in ds[:3]) for i in (0,1)]
    k=100*em/n
    g.barh(j,100,height=.46,color=pale)
    g.barh(j,k,height=.46,color=teal)
    for x,value,c in [(k/2,em,'white'),(50+k/2,n-em,ink)]:
        g.text(x,j,str(value),ha='center',va='center',color=c,weight='bold',fontsize=8)
g.set_yticks([0,1],['All sources','Missing source'])
panel(g,'(b)   Answer exact match')
g.set_xlabel('Exact (teal) and other answers (%)')
for a in (ax,g):
    a.invert_yaxis()
    a.set_xlim(0,100)
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y',length=0)
save(fig,'sources')

# Figure 4. Five tested budgets, plus B9 and B10 on identical samples.
fig,axes=plt.subplots(2,2,figsize=(7.1,4.6),layout='constrained')
for j,(key,name,a) in enumerate(zip(ds,names,axes.flat)):
    ps=np.asarray(data['budget'][key])
    assert ps.shape==(7,2)
    a.plot(*ps[:5].T,'o-',color=teal,label='BRACE-RAG',ms=5,mec='white',mew=.6)
    a.plot(*ps[5],'^',color=red,label='B9',ms=6)
    a.plot(*ps[6],'s',color=gray,label='B10',ms=5)
    panel(a,f"({'abcd'[j]})   {name}")
    lines(a)
    a.margins(y=.13)
    if j%2==0:a.set_ylabel('F1 (%)')
    if j>1:a.set_xlabel('Mean context length (tokens)')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncols=3,frameon=False)
save(fig,'budget')

# Figure 5. Pointwise intervals; symbol shape uses multiplicity-adjusted p.
fig,a=plt.subplots(figsize=(6.1,2.5),layout='constrained')
for i,((d,l,h),p) in enumerate(zip(data['ablation'],data['holm'])):
    assert l<=d<=h
    a.errorbar(d,i,xerr=[[d-l],[h-d]],fmt='D' if p<.05 else 'o',color=teal if p<.05 else gray,
               capsize=3,lw=1.5,ms=5,mfc=teal if p<.05 else 'white',mew=1.15)
a.axvline(0,color=ink,ls='--',lw=.85)
a.set_yticks(range(7),['A1  Bridge','A2  Calibration','A3  Lexical','A4  Selection','A5  Budget','A6  Ordering','A7  Anchoring'])
a.set_ylim(6.55,-.55)
a.set_xlabel('F1 difference (percentage points), full method minus variant')
lines(a,'x')
save(fig,'ablation')

# Figure 6. Use a sequential palette with a contrasting outline at the maximum.
grid=np.array(data['grid'])
assert grid.shape==(5,5)
fig,a=plt.subplots(figsize=(4.5,2.65),layout='constrained')
cmap=LinearSegmentedColormap.from_list('sea',['#F4F9F8','#ACDFD8','#308B8B','#12384E'])
# One vector quadrilateral per measured configuration. Row zero is at the top.
edges=np.arange(6)-.5
img=a.pcolormesh(edges,edges,grid,cmap=cmap,shading='flat',rasterized=False)
a.set_ylim(4.5,-.5)
for (i,j),z in np.ndenumerate(grid):
    a.text(j,i,f'{z:.2f}',ha='center',va='center',color='white' if img.norm(z)>.61 else '#102A42',
           weight='bold' if z==grid.max() else 'normal')
    if z==grid.max():a.add_patch(Rectangle((j-.47,i-.46),.94,.92,fill=False,edgecolor='#FFC466',lw=1.5))
a.set_xticks(range(5),['0','0.25','0.50','0.80','1.10'])
a.set_yticks(range(5),['0.30','0.45','0.58','0.72','0.88'])
a.set_xlabel('Redundancy penalty')
a.set_ylabel('Cross-encoder weight')
save(fig,'grid')

# Figure 7. Each row is [dataset, B2 milliseconds, BRACE milliseconds].
rows=data['timing_ms']
assert len(rows)==40
fig,(a,b)=plt.subplots(1,2,figsize=(7,2.95),layout='constrained')
top=max(max(r[1:]) for r in rows)*1.08
a.plot([0,top],[0,top],ls='--',color=gray,lw=.9)
for j,(key,name) in enumerate(zip(ds,names)):
    pairs=np.array([r[1:] for r in rows if r[0]==key])
    a.scatter(*pairs.T,marker='osD^'[j],color=[teal,gray,red,'#854979'][j],label=name,s=23,edgecolors='white',linewidth=.4)
a.set(xlim=(0,top),ylim=(0,top),xlabel='Full context (ms)',ylabel='BRACE-RAG (ms)')
panel(a,'(a)   Request latency')
a.legend(frameon=False,fontsize=7,loc='upper left',handletextpad=.18)
for j,label in enumerate(['Full context','BRACE-RAG']):
    obs=sorted(r[j+1] for r in rows)
    b.step([0]+obs+[top],np.r_[0,np.arange(1,41)*2.5,100],where='post',
           ls=['--','-'][j],lw=1.7,label=label,color=[gray,teal][j])
b.set(xlabel='Time to final answer (ms)',ylabel='Completed requests (%)',ylim=(-2,104),xlim=(0,top))
panel(b,'(b)   Empirical distribution')
b.legend(frameon=False,loc='lower right',fontsize=8)
for ax in (a,b):lines(ax)
save(fig,'timing')
