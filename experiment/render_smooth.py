"""Smooth GIF rendered from real training checkpoints (no trajectory interpolation)."""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
import tempfile
from render import ROOT, paths, draw, metrics, read_records, X, Y


def select_records(records):
    """Retain every 4-update frame around the learning transition, then thin late frames."""
    steps=records['step']; states=records['h']
    ids=np.r_[np.flatnonzero(steps<=1000),np.flatnonzero((steps>1000)&(steps<=4000))[::2],np.flatnonzero((steps>4000)&(steps<=12000))[::2]]
    # Equalize motion rather than update spacing in the slow late-learning regime.
    late=np.flatnonzero(steps>=12000)
    delta=np.sqrt(np.mean(np.diff(states[late],axis=0)**2,axis=(1,2,3)))
    cum=np.r_[0,np.cumsum(delta)]
    late_ids=late[np.searchsorted(cum,np.linspace(0,cum[-1],65)).clip(0,len(late)-1)]
    mandatory=np.flatnonzero(np.isin(steps,[0,280,791,1000,120000]))
    return np.unique(np.r_[ids,late_ids,mandatory,len(steps)-1]).astype(int)


def prepare_checkpoints(records_path):
    r=read_records(records_path); ids=select_records(r); q=r[ids]
    np.savez_compressed(ROOT/'checkpoints.npz',steps=q['step'],weights=q['w'],states=q['h'],inputs=X,labels=Y)
    print('Retained',len(q),'real training checkpoints',flush=True)


def render_chunk(args):
    indices,steps,states,dirname=args
    fig=plt.figure(figsize=(6.2,6.5),dpi=105,facecolor='white');ax=fig.add_axes([.025,.085,.91,.79],projection='3d');lc,sc=draw(ax,states[0]);
    fig.text(.5,.967,'Crescent classification',ha='center',va='top',fontsize=18)
    # Fixed positions and width prevent the metric labels jumping around.
    title=fig.text(.5,.922,'',ha='center',va='top',fontsize=10.2,color='#334155',family='DejaVu Sans Mono')
    fig.text(.5,.04,r'$L=64$ · width $64$ · $\sigma=1$ · full-batch Adam · 64 samples',ha='center',va='center',fontsize=10,color='#536171')
    fig.text(.5,.015,'Animation time = training updates; vertical axis = inference depth',ha='center',va='center',fontsize=9,color='#536171')
    for i,step,h in zip(indices,steps,states):
        lc.set_segments(paths(h));sc._offsets3d=(h[-1,:,0],h[-1,:,1],np.ones(64));mse,acc,*_=metrics(h)
        title.set_text(f'Update {int(step):>7,d}  |  MSE {mse:9.2e}  |  Accuracy {acc:6.1%}')
        fig.canvas.draw(); rgb=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy();Image.fromarray(rgb).save(Path(dirname)/f'{i:05d}.png',compress_level=1)
    plt.close(fig)
    return len(indices)


def make_smooth_gif(workers=4):
    with np.load(ROOT/'checkpoints.npz') as q: steps=q['steps'];states=q['states']
    n=len(steps)
    with tempfile.TemporaryDirectory(prefix='crescent_frames_') as tmp:
        chunks=np.array_split(np.arange(n),min(workers,n));tasks=[(c,steps[c],states[c],tmp) for c in chunks]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for count in pool.map(render_chunk,tasks):print('Rendered',count,'frames',flush=True)
        # A single shared palette prevents frame-dependent color shifts and dithering flicker.
        sample_indices=np.unique(np.linspace(0,n-1,18).astype(int));thumbs=[]
        for i in sample_indices:
            with Image.open(Path(tmp)/f'{i:05d}.png') as im: thumbs.append(im.resize((320,336),Image.Resampling.LANCZOS).convert('RGB'))
        sheet=Image.new('RGB',(320*6,336*3),'white')
        for j,im in enumerate(thumbs):sheet.paste(im,((j%6)*320,(j//6)*336))
        palette=sheet.quantize(colors=256,method=Image.Quantize.MEDIANCUT,dither=Image.Dither.NONE)
        frames=[];durations=[]
        for i,step in enumerate(steps):
            with Image.open(Path(tmp)/f'{i:05d}.png') as im:frames.append(im.convert('RGB').quantize(palette=palette,dither=Image.Dither.NONE))
            # Slow the feature-learning transition, then accelerate the very late regime.
            d=70 if step<=280 else 90 if step<=1000 else 65 if step<=12000 else 60
            if step==0:d=700
            elif step in (280,1000):d=250
            elif i==n-1:d=1400
            durations.append(d)
        out=ROOT/'crescent_training.gif'
        frames[0].save(out,save_all=True,append_images=frames[1:],duration=durations,loop=0,disposal=1,optimize=True,include_color_table=False)
        # Inspect the actual GIF metadata and preserve exact frame timing.
        with Image.open(out) as im:
            total=0
            for i in range(im.n_frames): im.seek(i);total+=im.info.get('duration',0)
            print('GIF verified:',im.n_frames,'frames,',im.size,'duration',total/1000,'seconds',flush=True)
        print('GIF size (MB)',out.stat().st_size/1e6,flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--records',type=Path);parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    if args.records is not None: prepare_checkpoints(args.records)
    make_smooth_gif(args.workers)
