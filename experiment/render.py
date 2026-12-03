"""Render actual saved activation trajectories, not interpolated or synthetic paths."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PIL import Image
import argparse, json
ROOT=Path(__file__).resolve().parent
D=np.load(ROOT/'dataset.npz'); X=D['inputs']; Y=D['labels']; targets=np.c_[1.5*Y,np.zeros(len(Y))]
COLORS=['#6795ad','#b1819e']
# Blue +1, mauve -1; the fixed stars denote class targets.
cl=np.where(Y>0, COLORS[0], COLORS[1]); depth=np.arange(65)/64
lims=((-2.5,2.5),(-2.1,1.9),(0,1.035))

def read_records(path):
    return np.fromfile(path,dtype=np.dtype([('step','<i4'),('w','<f4',(64,322)),('h','<f4',(65,64,2))]))

def forward(x,w):
    h=x.copy(); states=[h]
    for p in w:
        A=p[:128].reshape(2,64); b=p[128:192]; B=p[192:320].reshape(2,64).T; c=p[320:]
        h=h+(np.tanh(h@A+b)@B+c)/64; states.append(h)
    return np.array(states)

def metrics(h):
    mse=np.mean((h[-1]-targets)**2); acc=np.mean(h[-1,:,0]*Y>0)
    q=np.linalg.qr(np.c_[X,np.ones(len(X))])[0]; out=h[-1]; aff=q@(q.T@out)
    return mse,acc,np.sqrt(np.mean((out-aff)**2)),np.mean((out[:,0]>0)==(aff[:,0]>0))

def decorate(ax):
    ax.set(xlim=lims[0],ylim=lims[1],zlim=lims[2],xlabel='$h_1$',ylabel='$h_2$',zlabel='Network depth')
    ax.set_xticks([-2,-1,0,1,2]);ax.set_yticks([-2,-1,0,1]);ax.set_zticks([0,.2,.4,.6,.8,1.]); ax.zaxis.set_tick_params(pad=3)
    ax.view_init(elev=23,azim=-57);ax.set_box_aspect((1,0.86,1.23))
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.pane.set_facecolor((.96,.97,.98,1));axis.pane.set_edgecolor((.86,.89,.92,1))
        axis._axinfo['grid']['color']=(.82,.86,.9,.65)
    ax.tick_params(labelsize=8,pad=1)
    ax.scatter([1.5,-1.5],[0,0],[1.008,1.008],c=COLORS,s=84,marker='*',depthshade=False,edgecolors='white',linewidths=.4)

def paths(h):
    return np.concatenate([h,np.broadcast_to(depth[:,None,None],(65,64,1))],axis=2).transpose(1,0,2)

def draw(ax,h):
    decorate(ax)
    lc=Line3DCollection(paths(h),colors=cl,linewidths=.9,alpha=.72);ax.add_collection3d(lc)
    sc=ax.scatter(h[-1,:,0],h[-1,:,1],np.ones(64),c=cl,s=14,depthshade=False,edgecolors='none',alpha=.9)
    return lc,sc

def header(fig,step,h,stage=None):
    mse,acc,*_=metrics(h)
    title=stage or 'Crescent classification'
    fig.text(.5,.966,title,ha='center',va='top',fontsize=17,weight='medium')
    fig.text(.5,.915,f'Update {step:,}   |   MSE {mse:.3g}   |   Training accuracy {acc:.1%}',ha='center',va='top',fontsize=11,color='#455569')

def make_single(h,step,stage,path):
    fig=plt.figure(figsize=(5.55,5.9),dpi=220,facecolor='white');ax=fig.add_axes([.025,.055,.91,.82],projection='3d');draw(ax,h);header(fig,step,h,stage)
    fig.savefig(path,dpi=220,facecolor='white');plt.close(fig)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--records',type=Path,default=None);parser.add_argument('--no-gif',action='store_true');args=parser.parse_args()
    if args.records is not None:
        from render_smooth import prepare_checkpoints
        prepare_checkpoints(args.records)
    q=np.load(ROOT/'checkpoints.npz');steps=q['steps'];weights=q['weights'];states=q['states'];sel=[0,280,1000,int(steps[-1])];ix=[int(np.where(steps==s)[0][0]) for s in sel]; stages=['Initialization','Approximately affine','Perfect classification','Late-time contraction']
    (ROOT/'snapshots').mkdir(exist_ok=True)
    # Validate all selected training states using independent NumPy inference.
    for stage,idx in zip(stages,ix):
        h=states[idx]; err=np.max(np.abs(forward(X.astype(np.float32),weights[idx])-h)); assert err<3e-5,err
        print(stage,steps[idx],metrics(h),'replay_max_abs',err,flush=True)
    for k,(stage,idx) in enumerate(zip(stages,ix)):
        make_single(states[idx],int(steps[idx]),stage,ROOT/'snapshots'/f'{k+1:02d}_{int(steps[idx]):06d}.png')
    fig=plt.figure(figsize=(11.0,10.0),dpi=180,facecolor='white');fig.subplots_adjust(left=.035,right=.96,bottom=.06,top=.865,wspace=.04,hspace=.24)
    for j,(stage,idx) in enumerate(zip(stages,ix)):
        ax=fig.add_subplot(2,2,j+1,projection='3d');draw(ax,states[idx]);mse,acc,*_=metrics(states[idx]);ax.set_title(f'({chr(97+j)}) {stage}\nUpdate {steps[idx]:,}  |  MSE {mse:.3g}  |  {acc:.1%}',fontsize=12,pad=9)
    fig.suptitle(r'Crescent classification: evolution of inference trajectories ($\sigma=1$)',fontsize=16,y=.97)
    fig.savefig(ROOT/'crescent_snapshots.png',dpi=180);plt.close(fig)
    # A separate view of actual input-space decision boundaries, to verify the affine and nonlinear stages.
    gx=np.linspace(-2.5,2.5,240);gy=np.linspace(-2.1,1.9,220);xx,yy=np.meshgrid(gx,gy);grid=np.c_[xx.ravel(),yy.ravel()].astype(np.float32)
    fig,axs=plt.subplots(1,4,figsize=(13,3.7),dpi=180,sharex=True,sharey=True);fig.subplots_adjust(left=.055,right=.99,bottom=.14,top=.80,wspace=.10)
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    for j,(ax,stage,idx) in enumerate(zip(axs,stages,ix)):
        z=forward(grid,weights[idx])[-1,:,0];zz=z.reshape(xx.shape)
        ax.contourf(xx,yy,zz,levels=[-1e6,0,1e6],colors=[COLORS[1],COLORS[0]],alpha=.19);ax.contour(xx,yy,zz,levels=[0],colors=['#344353'],linewidths=1.4)
        if j==1:
            M=np.c_[grid,np.ones(len(grid))];coef=np.linalg.lstsq(M,z,rcond=None)[0];zf=M@coef;ax.contour(xx,yy,zf.reshape(xx.shape),levels=[0],colors=['#344353'],linestyles='--',linewidths=.85); print('Affine-stage decision agreement on plotted grid',np.mean((z>0)==(zf>0)),flush=True)
        ax.scatter(X[:,0],X[:,1],c=cl,s=20,edgecolors='white',linewidths=.35,zorder=4)
        ax.set(xlim=lims[0],ylim=lims[1],xlabel='$x_1$');ax.set_aspect('equal');ax.set_title(f'({chr(97+j)}) {stage}\nUpdate {steps[idx]:,}',fontsize=10);ax.grid(alpha=.12)
    axs[0].set_ylabel('$x_2$');fig.suptitle('Decision boundaries in input space',fontsize=15,y=.97)
    fig.text(.5,.025,'Solid line: actual zero contour of output coordinate $h_1$   |   Dashed line (b): affine fit',ha='center',fontsize=10,color='#465464')
    fig.savefig(ROOT/'crescent_decision_boundaries.png',dpi=180);plt.close(fig)
    if args.no_gif:return
    from render_smooth import make_smooth_gif
    make_smooth_gif()
if __name__=='__main__':main()
