"""Learn a sparse joint-action support and a tree regressor on observed supported attempts."""
import numpy as np

def joint_keys(actions):
    a=np.ascontiguousarray(actions,dtype=np.int32)
    return a.view(np.dtype((np.void,a.shape[1]*a.dtype.itemsize))).reshape(-1)

def features(obs,actions,k,relative):
    x=np.asarray(obs,dtype=np.float32)
    onehot=np.eye(k,dtype=np.float32)[actions]
    if relative:
        i,j=np.triu_indices(x.shape[-1],1)
        delta=x[:,:,i]-x[:,:,j]
        # The same pairwise feature transform applies to every local observation.
        local=np.concatenate((x,delta,np.abs(delta),onehot),axis=-1)
        return np.concatenate((local.reshape(len(x),-1),local.min(1),local.max(1)),-1)
    return np.concatenate((x.reshape(len(x),-1),onehot.reshape(len(x),-1)),-1)

def fit(obs,actions,raw,k,relative,seed,weights=None):
    from sklearn.ensemble import ExtraTreesRegressor
    support=np.unique(actions[raw!=0],axis=0)
    if not len(support):return None
    selected=np.isin(joint_keys(actions),joint_keys(support))
    rows=features(obs[selected],actions[selected],k,relative)
    estimator=ExtraTreesRegressor(n_estimators=24,max_depth=16,min_samples_leaf=2,max_features=.5,
                                  random_state=seed,n_jobs=1)
    estimator.fit(rows,raw[selected],sample_weight=weights[selected] if weights is not None else None)
    trees=[e.tree_ for e in estimator.estimators_]
    width=max(t.node_count for t in trees)
    def array(name,dtype,fill):
        y=np.full((len(trees),width),fill,dtype=dtype)
        for e,t in enumerate(trees):y[e,:t.node_count]=np.asarray(getattr(t,name)).reshape(-1)
        return y
    model=dict(support=support.astype(np.int32),k=np.array(k),relative=np.array(relative),
                left=array("children_left",np.int32,-1),right=array("children_right",np.int32,-1),
                feature=array("feature",np.int32,0),threshold=array("threshold",np.float64,0.),
                value=array("value",np.float32,0.))
    ix=np.flatnonzero(selected)[:128]
    np.testing.assert_allclose(score_supported(model,obs[ix],actions[ix]),estimator.predict(rows[:len(ix)]),rtol=1e-6,atol=1e-7)
    return model

def score_supported(model,obs,actions):
    x=features(obs,actions,int(model["k"]),bool(model["relative"]))
    trees=np.arange(len(model["left"]))[None,:]
    node=np.zeros((len(x),trees.size),np.int32)
    sample=np.arange(len(x))[:,None]
    while True:
        left=model["left"][trees,node]
        active=left>=0
        if not active.any():break
        f=model["feature"][trees,node]
        go=x[sample,np.maximum(f,0)]<=model["threshold"][trees,node]
        node=np.where(active,np.where(go,left,model["right"][trees,node]),node)
    return model["value"][trees,node].mean(1)

def expectations(model,obs,actions,pi):
    n=len(obs);result=np.zeros(actions.shape,np.float32);executed=np.zeros(n,np.float32)
    if model is None:return result,executed
    for joint in model["support"]:
        supplied=np.broadcast_to(joint,actions.shape)
        value=score_supported(model,obs,supplied)
        same=actions==joint
        executed+=value*same.all(1)
        p=pi[:,np.arange(actions.shape[1]),joint]
        left=np.column_stack((np.ones(n),np.cumprod(p[:,:-1],axis=1)))
        right=np.column_stack((np.cumprod(p[:,1:][:,::-1],axis=1)[:,::-1],np.ones(n)))
        result+=value[:,None]*same*left*right
    return result,executed
