import torch, numpy as np
ck = torch.load('extensions/pinn/checkpoints/pinn_checkpoint.pt', map_location='cpu', weights_only=False)
Xv = ck['X_va']; yv = ck['y_va']
print('X_va shape:', Xv.shape, '  NaN in X_va:', np.isnan(Xv).any())
print('y_va shape:', yv.shape, '  NaN in y_va:', np.isnan(yv).any())
print('y_va sample:', yv[:3])
print('NaN rows in y_va:', np.where(np.isnan(yv).any(axis=1)))
print()
Xt = ck['X_tr']; yt = ck['y_tr']
print('X_tr shape:', Xt.shape, '  NaN in X_tr:', np.isnan(Xt).any())
print('adam_val[:10]:', ck['history']['adam_val'][:10])
print('adam_train[:5]:', ck['history']['adam_train'][:5])
