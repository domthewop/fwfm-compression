"""Generate objective landscapes and compression comparison figures."""
import argparse,itertools
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from scipy.optimize import minimize
p=argparse.ArgumentParser();p.add_argument('--results-dir',type=Path,default=Path(__file__).resolve().parents[1]/'results');p.add_argument('--out',type=Path,default=Path(__file__).parent);args=p.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,'figure.dpi':160,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
S=np.array(list(itertools.product([-1.,1.],repeat=4)));n=len(S)
U=np.zeros((n,4,2));U[:,:2,0]=S[:,:2];U[:,2:,1]=S[:,2:];V=U+np.array([1.,0.]);i,j=np.triu_indices(4,1);w=((i==0)&(j==1)|((i==2)&(j==3))).astype(float)
Z=np.einsum('nkd,nkd->nk',V[:,i],V[:,j]);Zc=np.einsum('nkd,nkd->nk',U[:,i],U[:,j]); G=Z.T@Z/n;Gc=Zc.T@Zc/n
# Exact population ridge, intercept free; lambda=1 for coefficients of the orthonormal sign functions.
H=np.column_stack([np.ones(n),S]);pen=np.diag([0,1,1,1,1]);B=np.linalg.solve(H.T@H/n+pen,H.T@Z/n);Res=Z-H@B;Gr=Res.T@Res/n+B.T@pen@B;Gpred=Res.T@Res/n

def residual(x,y):
    return w-np.stack([x*x,x*y,x*y,x*y,x*y,y*y],axis=-1)
def q(e,M):return np.einsum('...i,ij,...j->...',e,M,e)
def nuc(x,y):
    a=1-x*x;b=1-y*y;d=np.sqrt((a-b)**2+16*x*x*y*y)
    return abs(a)+abs(b)+abs((a+b+d)/2)+abs((a+b-d)/2)
funcs=[lambda x,y:nuc(x,y),lambda x,y:q(residual(x,y),np.eye(6))*2,lambda x,y:q(residual(x,y),G),lambda x,y:q(residual(x,y),Gr),lambda x,y:q(residual(x,y),Gc)]
labels=['Nuclear norm','Squared Frobenius norm','Frozen-additive logit MSE','Zero-anchored ridge','Mean-compensated logit MSE']
subs=['Yahoo §5.4 criterion','Coefficient-space control','Prediction-aware control','Penalized functional objective','Centered functional objective']
xy=np.linspace(0,1.35,181);X,Y=np.meshgrid(xy,xy);vals=[f(X,Y) for f in funcs];mins=[];rows=[]
for k,f in enumerate(funcs):
    candidates=[minimize(lambda z:float(f(*z)),[x,y],method='Powell',bounds=[(0,1.35)]*2,options={'xtol':1e-11,'ftol':1e-11}) for x,y in itertools.product([0,.3,.7,1,1.35],repeat=2)]
    # Include exact special points to handle nonsmooth nuclear norm and boundary minima.
    candidates += [type('C',(),{'x':np.array(z),'fun':f(*z)}) for z in [(0,1),(1,0),(1,1),(0,0)]]
    b=min(candidates,key=lambda a:a.fun);m=np.asarray(b.x);mins.append(m);e=residual(*m);rows.append(dict(objective=labels[k],x=m[0],y=m[1],objective_value=b.fun,nuclear=nuc(*m),frobenius_sq=2*q(e,np.eye(6)),raw_mse=q(e,G),achieved_mse=q(e,Gpred if k==3 else Gc if k==4 else G)))
print(pd.DataFrame(rows).to_string(index=False));pd.DataFrame(rows).to_csv(out/'synthetic_minima.csv',index=False)

def save(fig,name):
    fig.savefig(out/(name+'.png'),dpi=190,bbox_inches='tight',facecolor='white');fig.savefig(out/(name+'.pdf'),bbox_inches='tight',facecolor='white');plt.close(fig)
fig=plt.figure(figsize=(12,9.0));fig.subplots_adjust(left=.02,right=.98,top=.88,bottom=.075,wspace=.02,hspace=.17);fig.suptitle('Rank-one objective surfaces',fontsize=19,fontweight='bold')
for k in [0,1,2,4]:
    ax=fig.add_subplot(2,2,[0,1,2,4].index(k)+1,projection='3d',computed_zorder=False);z=vals[k];ax.plot_surface(X,Y,z,cmap='viridis',rstride=4,cstride=4,linewidth=.15,antialiased=True,alpha=.96,zorder=1);m=mins[k];points=[(1,0),(0,1)] if k in (0,1) else [m];
    for pt in points: ax.scatter(*pt,funcs[k](*pt),s=55,c='white',edgecolor='black',depthshade=False,linewidth=1.3,zorder=10);
    ax.set(xlabel='x',ylabel='y',zlabel='Objective');ax.set_title(f'{labels[k]}\n{subs[k]}',pad=5);ax.view_init(29,-125);ax.set_box_aspect((1,1,.67));ax.tick_params(labelsize=8)
fig.text(.5,.018,'Exact 16-state synthetic example · a = (x, x, y, y), rank one · independent vertical scales · white markers: slice minima',ha='center',fontsize=9)
save(fig,'01_landscapes')
fig,axs=plt.subplots(2,3,figsize=(13,8),layout='constrained');fig.suptitle('Objective contours and population logit MSE',fontsize=19,fontweight='bold')
for k,ax in enumerate(axs.flat[:5]):
    z=vals[k];levels=np.linspace(z.min(),z.max(),30);im=ax.contourf(X,Y,z,levels=levels,cmap='viridis');ax.contour(X,Y,z,levels=levels[::4],colors='white',alpha=.35,linewidths=.65);m=mins[k];points=np.array([(1,0),(0,1)] if k in (0,1) else [m]);ax.scatter(points[:,0],points[:,1],marker='*',s=150,c='white',edgecolor='#172334',linewidth=1.1,zorder=4,clip_on=False);ax.set(xlabel='x',ylabel='y',title=labels[k],aspect='equal');ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1]);fig.colorbar(im,ax=ax,shrink=.75,pad=.03)
ax=axs.flat[5];r=pd.DataFrame(rows);labs=['Nuclear','Frobenius','Raw MSE','Ridge','Centered'];ax.barh(labs,r.achieved_mse,color=['#576b80']*4+['#0b887d']);ax.invert_yaxis();ax.set(title='Population logit MSE',xlabel='Exact population logit MSE');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
for k,v in enumerate(r.achieved_mse):ax.text(v+.02*max(r.achieved_mse),k,f'{v:.3g}',va='center',fontsize=9)
ax.set_xlim(0,max(r.achieved_mse)*1.23)
fig.text(.5,-.018,'Independent synthetic fields. Matrix criteria use representative minimum (1,0) for the bar chart; anchored ridge coincides with centered here.',ha='center',fontsize=9)
save(fig,'02_contours')
# Rank-one results at the recorded calibration sizes.
def read(dataset):
    return pd.read_csv(args.results_dir/dataset/'confirmatory'/'results.csv')
fig,axs=plt.subplots(1,2,figsize=(12.3,5.2),layout='constrained',sharey=True);fig.suptitle('Held-out logit MSE by compression method',fontsize=18,fontweight='bold')
methods=['magnitude_pruned','nuclear','raw_full','centered_full'];pretty=['Magnitude\npruning','Nuclear-norm\nDPLR','Functional\nDPLR','Mean-compensated\nDPLR']; colors=['#9a9a9a','#667e99','#ce9252','#16877c']
for d,ax in zip(['avazu','criteo'],axs):
    a=read(d);a=a[(a['rank']==1)&((a.cal_n==80000)|((a.method=='magnitude_pruned')&(a.cal_n==0)))];g=a.groupby('method').mse;ys=[g.get_group(m).mean() for m in methods]; ax.scatter(range(4),ys,c=colors,s=130,marker='D',zorder=4,edgecolor='white',linewidth=1)
    for k,m in enumerate(methods):
        v=g.get_group(m).to_numpy();ax.scatter(k+np.linspace(-.16,.16,len(v)),v,color=colors[k],s=22,alpha=.8,zorder=3);ax.vlines(k,v.min(),v.max(),color=colors[k],linewidth=2,alpha=.7);ax.annotate(f'{ys[k]:.4f}',(k,max(v)),xytext=(0,10),textcoords='offset points',ha='center',fontsize=9)
    ax.set(yscale='log',xticks=range(4),xticklabels=pretty,title=d.title());ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.set_ylim(.002, max(.4,max(ys)*3));ax.tick_params(axis='x',labelsize=9)
axs[0].set_ylabel('Held-out squared logit distortion (log scale)');fig.text(.5,-.02,'Rank one; archived confirmatory outputs, 80,000 calibration rows where used. Diamonds: means; dots: five training seeds. Nuclear baseline: approximate criterion from Shtoff et al. (2024).',ha='center',fontsize=9)
save(fig,'03_empirical_comparison')

# Residual spectra for the four-field example.
fig,axs=plt.subplots(1,3,figsize=(12.5,4.3),layout='constrained',gridspec_kw={'width_ratios':[1,1,1.3]});fig.suptitle('Interaction residual matrices and singular values',fontsize=16,fontweight='bold')
for ax,k in zip(axs[:2],[0,4]):
    e=residual(*mins[k]);E=np.zeros((4,4));E[i,j]=e;E[j,i]=e;im=ax.imshow(E,cmap='RdBu_r',vmin=-1,vmax=1);ax.set(title=('Nuclear-norm residual' if k==0 else 'Compensated residual'),xticks=range(4),yticks=range(4),xticklabels=range(1,5),yticklabels=range(1,5),xlabel='Field',ylabel='Field');
    for r0,c0 in itertools.product(range(4),repeat=2):ax.text(c0,r0,f'{E[r0,c0]:.0f}',ha='center',va='center',color='white' if abs(E[r0,c0])>.65 else '#202020',fontsize=11)
    ax.text(.5,-.22,f'Logit MSE = {rows[k]["achieved_mse"]:.3g}',transform=ax.transAxes,ha='center',fontweight='bold')
ax=axs[2]
for k,lab,c in [(0,'Nuclear norm','#667e99'),(2,'Functional','#ce9252'),(4,'Compensated','#16877c')]:
    e=residual(*mins[k]);E=np.zeros((4,4));E[i,j]=e;E[j,i]=e;ax.plot(np.arange(1,5),np.linalg.svd(E,compute_uv=False),'-o',label=lab,color=c)
ax.set(title='Residual singular-value spectra',xlabel='Singular-value index',ylabel='Singular value',xticks=range(1,5));ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=9)
fig.text(.5,-.035,'Exact four-field example. Synthetic spectrum comparison motivated by Shtoff et al. (2024), Fig. 2.',ha='center',fontsize=9)
save(fig,'04_residual_spectra')
