"""Sparse reward regression using distances among short blocks of numeric observations."""
import numpy as np
from forest import joint_keys

def representation(obs,actions,k):
    x=np.asarray(obs,dtype=np.float32)
    parts=[x,np.eye(k,dtype=np.float32)[actions]]
    for width in range(1,min(3,x.shape[-1]-1)+1):
        windows=np.lib.stride_tricks.sliding_window_view(x,width,axis=-1)
        i,j=np.triu_indices(windows.shape[-2],1)
        delta=np.abs(windows[:,:,i,:]-windows[:,:,j,:])
        parts.append(delta.sum(-1))
        if width>1:parts.append(delta.max(-1))
    local=np.concatenate(parts,axis=-1)
    return np.concatenate((local.min(1),local.max(1),local.mean(1),local.reshape(len(x),-1)),axis=-1)

def fit(obs,actions,raw,k,seed,weights=None):
    from sklearn.tree import DecisionTreeRegressor
    support=np.unique(actions[raw!=0],axis=0)
    if not len(support):return None
    selected=np.isin(joint_keys(actions),joint_keys(support))
    x,a,y=obs[selected],actions[selected],raw[selected]
    w=weights[selected].copy() if weights is not None else np.ones(len(y))
    z=np.concatenate([representation(x[i:i+256],a[i:i+256],k) for i in range(0,len(x),256)])
    # Balance the contribution of event and zero examples to split discovery.
    # Estimate every leaf's signed reward in the original observed distribution.
    split_w=w.copy()
    for which in (y==0,y!=0):
        mass=w[which].sum()
        if mass>0:split_w[which]/=mass
    tree=DecisionTreeRegressor(max_depth=8,min_samples_leaf=3,random_state=seed)
    tree.fit(z,y,sample_weight=split_w)
    leaf=tree.apply(z)
    total=np.bincount(leaf,weights=w,minlength=tree.tree_.node_count)
    value=np.bincount(leaf,weights=w*y,minlength=tree.tree_.node_count)/np.maximum(total,1e-20)
    t=tree.tree_
    model=dict(k=np.array(k),support=support.astype(np.int32),left=t.children_left,right=t.children_right,
               feature=t.feature,threshold=t.threshold,value=value.astype(np.float32))
    np.testing.assert_allclose(score(model,x[:128],a[:128]),value[leaf[:128]],atol=1e-7)
    return model

def score(model,obs,actions):
    x=representation(obs,actions,int(model["k"]))
    node=np.zeros(len(x),dtype=np.int64);samples=np.arange(len(x))
    while True:
        left=model["left"][node];live=left>=0
        if not live.any():break
        take=x[samples,np.maximum(0,model["feature"][node])]<=model["threshold"][node]
        node=np.where(live,np.where(take,left,model["right"][node]),node)
    return model["value"][node]

def expectations(model,obs,actions,pi):
    n=len(obs);out=np.zeros(actions.shape,np.float32);executed=np.zeros(n,np.float32)
    if model is None:return out,executed
    for u in model["support"]:
        v=score(model,obs,np.broadcast_to(u,actions.shape));same=actions==u;p=pi[:,np.arange(actions.shape[1]),u]
        left=np.column_stack((np.ones(n),p[:,:-1].cumprod(1)))
        right=np.column_stack((p[:,1:][:,::-1].cumprod(1)[:,::-1],np.ones(n)))
        out+=v[:,None]*same*left*right;executed+=v*same.all(1)
    return out,executed
