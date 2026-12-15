"""Versioned literal/native observation weld; never used to mutate a route cell."""
import base64
import hashlib
import numpy as np

SCHEMA="x369.literal-signed-port-observation.v1"
ATOL=5e-4
RTOL=2e-3

def need(ok,msg):
    if not ok:raise ValueError(msg)

def encode(a,dtype):
    raw=np.ascontiguousarray(a,dtype=dtype).tobytes()
    return dict(bytes=base64.b64encode(raw).decode("ascii"),sha256=hashlib.sha256(raw).hexdigest())

def decode(q,dtype,shape):
    need(set(q)=={"bytes","sha256"},"port payload schema")
    size=int(np.prod(shape))*np.dtype(dtype).itemsize
    need(len(q["bytes"])==4*((size+2)//3),"port payload length")
    raw=base64.b64decode(q["bytes"],validate=True)
    need(len(raw)==size and hashlib.sha256(raw).hexdigest()==q["sha256"],"port payload identity")
    return np.frombuffer(raw,dtype=dtype).reshape(shape)

def layer(lids,lsigns,lweights,nids,nsigns,nweights,*,allow_transport):
    a,s,w,b,t,v=map(np.asarray,(lids,lsigns,lweights,nids,nsigns,nweights))
    need(a.ndim==3 and a.size>0 and all(z.shape==a.shape for z in (s,w,b,t,v)),"complete selected ports")
    need(a.dtype.kind in "iu" and b.dtype.kind in "iu" and np.all(a>=0) and np.all(b>=0),"integer expert IDs")
    need(all(z.dtype==np.float32 and np.isfinite(z).all() for z in (s,w,t,v)),"finite FP32 signed ports")
    need(np.all(w>=0) and np.all(v>=0),"nonnegative mixture weights")
    relation=a[..., :,None]==b[...,None,:]
    need(np.all(relation.sum(-1)==1) and np.all(relation.sum(-2)==1),"bijective selected expert identities")
    p=relation.argmax(-1);inv=p.argsort(-1)
    need(np.array_equal(np.take_along_axis(b,p,-1),a)
         and np.array_equal(np.take_along_axis(a,inv,-1),b)
         and np.array_equal(np.take_along_axis(t,p,-1),s)
         and np.array_equal(np.take_along_axis(s,inv,-1),t),"exact signed BIDI")
    raw_ids=bool(np.array_equal(a,b));raw_signs=bool(np.array_equal(s,t))
    need(raw_ids or (allow_transport and a.shape[-1]==2),"raw order required outside registered factored top2")
    aligned=np.take_along_axis(v,p,-1)
    need(np.allclose(w,aligned,atol=ATOL,rtol=RTOL,equal_nan=False),"aligned mixture differs")
    result=dict(shape=list(a.shape),raw_ids_exact=raw_ids,raw_signs_exact=raw_signs,
        nonidentity_sites=int(np.any(p!=np.arange(a.shape[-1]),axis=-1).sum()),
        literal_ids=encode(a,"<i8"),literal_signs=encode(s,"<f4"),literal_weights=encode(w,"<f4"),
        native_ids=encode(b,"<i8"),native_signs=encode(t,"<f4"),native_weights=encode(v,"<f4"),
        forward=encode(p,"<i8"),inverse=encode(inv,"<i8"))
    return aligned,result

def receipt(layers,registered_routes,*,allow_transport):
    need(len(layers)>0 and len(layers)==len(registered_routes),"registered layer coverage")
    registered=[]
    for q,(ids,signs) in zip(layers,registered_routes):
        shape=tuple(q["shape"])
        need(np.array_equal(decode(q["native_ids"],"<i8",shape),ids)
             and np.array_equal(decode(q["native_signs"],"<f4",shape),signs),"raw registered/native ordered equality")
        registered.append(dict(ids=encode(ids,"<i8"),signs=encode(signs,"<f4")))
    return dict(schema=SCHEMA,allow_transport=allow_transport,layers=layers,registered=registered,
        raw_ordered_gate_passed=all(q["raw_ids_exact"] and q["raw_signs_exact"] for q in layers),
        registered_ordered_exact=True,nonidentity_sites=sum(q["nonidentity_sites"] for q in layers))

def verify(q,*,allow_transport,batch):
    need(q["schema"]==SCHEMA and q["allow_transport"] is allow_transport and q["registered_ordered_exact"] is True,"versioned observation contract")
    reconstructed=[];registered=[]
    need(len(q["registered"])==len(q["layers"]),"registered witness coverage")
    for record,source in zip(q["layers"],q["registered"]):
        shape=tuple(record["shape"])
        need(len(shape)==3 and all(type(d) is int and d>0 for d in shape) and shape[0]==batch,"observation extent")
        names=("literal_ids","literal_signs","literal_weights","native_ids","native_signs","native_weights")
        arrays=[decode(record[n],"<i8" if n.endswith("_ids") else "<f4",shape) for n in names]
        _,actual=layer(*arrays,allow_transport=allow_transport)
        need(record==actual,"replayed signed port witness")
        reconstructed.append(actual);registered.append((decode(source["ids"],"<i8",shape),decode(source["signs"],"<f4",shape)))
    need(q==receipt(reconstructed,registered,allow_transport=allow_transport),"observation summary identity")
    return True
