from js import notifyProgress
def run_web(raw):
    req=json.loads(raw)
    path=req.get("path")
    if path:
        x,y,ct,info,meta=load_any(path)
        meta=meta or {}
    else:
        x=np.linspace(.3,3.5,641)
        demo=XRRFit(x,np.ones(len(x)))
        demo.window=(.3,3.5)
        demo.set_layer(0,"SiO2",t=80,rho=2.18,sigma=.45)
        demo.inst.update(S=5e6,bg=2.,smear=.005)
        y=np.random.default_rng(7).poisson(demo.model(x)).astype(float)
        info,meta,ct="合成示例 · SiO₂ 80 nm / Si · 641 点",{},1
    if len(x)<15 or not np.isfinite(x+y).all() or max(y)<=0:
        raise ValueError("需要至少 15 个有效角度点及正强度")
    f=XRRFit(x,y,ct,meta.get('lambda') or LAMBDA_CU_KA1)
    f.slit_mm=meta.get("div_height")
    f.window=(float(min(x)),float(max(x)))
    f.set_layer(0)
    f.inst.update(S=float(max(y)),bg=max(0.,float(np.median(y[-max(3,len(y)//10):]))))
    cfg=req.get("cfg")
    if cfg:
        f.layers=[]
        for i,l in enumerate(cfg["layers"]):
            f.set_layer(i,l["name"])
            f.layers[i].update(l)
        f.sub=cfg["sub"]
        f.free_sub_sigma=cfg["freeSub"]
        f.inst.update(cfg["inst"])
        f.free_inst.update(cfg["free"])
        f.auto_tail=cfg["tail"]
        f.window=cfg["window"]
        f.lam=cfg["lam"]
        f.sys_err=cfg["sys"]
        if req.get('batch'):
            f.lam=meta.get("lambda") or f.lam
            if f.free_inst["S"]: f.inst["S"]=float(max(y))
            if f.free_inst["bg"]: f.inst["bg"]=max(0.,float(np.median(y[-max(3,len(y)//10):])))
    if not 0 < f.lam < 100 or not 0<=f.sys_err<=1 or not 0<f.window[1]-f.window[0]<=180:
        raise ValueError("请核对波长、系统误差和 2θ 区间")
    f._prepare()
    if len(f._X)<15: raise ValueError("区间内正强度点不足 15 个")
    est=f.estimate_thickness()
    if not cfg:
        if est and .2<=est<=2000:f.layers[0]['t']=est
        if not path:
            f.layers[0]['t']=80.
            f.inst.update(S=5e6,bg=2.,smear=.005)
    res=None
    if req.get('fit'):
        p,lo,hi,names,free=f._pack()
        if not free.any():raise ValueError("请勾选至少一个拟合参数")
        if sum(free)>=len(f._X):raise ValueError("自由参数过多")
        if free.sum()==1 and free[0] and not req.get('global'):
            f._LO,f._HI=lo,hi
            best=f._lsq(p,free)
            res=f._finalize(p,free,names,np.where(free)[0],best)
        elif req.get('global'): res=f.global_fit(progress=notifyProgress)
        else: res=f.fit(progress=notifyProgress)
    p=f._pack()[0] if res is None else res['values']
    residual=f._resid_full(p)
    z,sld=f.profile()
    conf=dict(layers=f.layers,sub=f.sub,freeSub=f.free_sub_sigma,inst=f.inst,free=f.free_inst,window=f.window,lam=f.lam,sys=f.sys_err,tail=f.auto_tail)
    data=dict(cfg=conf,info=info,meta=meta_summary(meta),est=est,x=f._X,y=f._Yref,model=f.model(f._X),resid=residual,z=z,sld=sld*1e6,materials=MATERIALS)
    if res:
        data.update(chi=res['chi2'],warnings=verdict(res,f),params=list(zip(res['names'],res['values'],res['errors'],res['free'],res['at_bound'])))
    return json.dumps(data,default=lambda v:v.tolist(),allow_nan=False)
