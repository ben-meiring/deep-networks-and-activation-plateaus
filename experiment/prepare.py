"""Create the exact sigma=1 seed-0 initialization used by the original model."""
from pathlib import Path
import numpy as np
import zipfile,io
root=Path(__file__).resolve().parent
if not (root/'dataset.npz').exists():
    with zipfile.ZipFile(root.parent/'resnet_bending_plots(3).zip') as z:
        data=np.load(io.BytesIO(z.read('resnet_bending_plots/data/dataset.npz')))
        np.savez_compressed(root/'dataset.npz', inputs=data['inputs'],labels=data['labels'],test_inputs=data['test_inputs'],test_labels=data['test_labels'])
d=np.load(root/'dataset.npz'); x=d['inputs']; y=d['labels']; L=64; m=64; sigma=1.; rng=np.random.default_rng(0)
p=np.zeros((L,5*m+2));p[:,:2*m]=sigma*rng.normal(size=(L,2*m))/np.sqrt(2);p[:,3*m:5*m]=sigma*rng.normal(size=(L,2*m))*.02
p[:,3*m:5*m]=p[:,3*m:5*m].reshape(L,m,2).transpose(0,2,1).reshape(L,2*m)
with open(root/'initial.bin','wb') as f:
    for arr in [x,y,p]: np.asarray(arr,dtype='<f4').tofile(f)
