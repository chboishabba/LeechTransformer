"""Exact bounded composition checks; no empirical LLM speed/quality claim.
Attribution: Model Carving (Zheng/Sharma), MemOnce (Nie et al.), DCA
(Heddes et al.), Stanford Plato's Key (Cheng et al.); original Leech-LILA
Anatolii Kornienko. DASHI structured composition and counterexamples.
"""
import json
import random
import sympy as s


def run():
    counts = {}
    def check(name, condition):
        assert bool(condition), name
        counts[name] = counts.get(name, 0) + 1
    rho, phi, t = s.symbols('rho phi t', real=True)
    extra = t*rho*phi/(1-phi)
    check('carving_compute', s.cancel((1-phi)*(rho*t+extra)-rho*t)==0)
    a,b,h=s.symbols('a b h')
    check('duplicate_unit', s.expand(a*h+b*h-(a+b)*h)==0)
    # Common retained coordinates and exact duplicate responses. Independent
    # depth read weights can differ; a zero-write layer is not read later.
    rng=random.Random(369)
    def mat(n,m):return s.Matrix(n,m,[rng.randint(-3,3) for _ in range(n*m)])
    for _ in range(64):
        z=mat(3,2); lift=mat(2,6)
        history=z*lift
        wq,wk,wv=mat(6,4),mat(6,4),mat(6,5)
        q=history*wq
        dense_scores=q*(history*wk).T
        direct_scores=(q*(lift*wk).T)*z.T
        check('joint_rank_key_scores', dense_scores==direct_scores)
        weights=mat(2,3) # arbitrary, hence also any shared softmax weights
        check('joint_rank_values', weights*(history*wv)==(weights*z)*(lift*wv))
        u=mat(1,1); incoming=u.col_join(u)
        # Duplicate *nonlinear* response, with independent outgoing columns.
        out=mat(2,2); activation=incoming.applyfunc(lambda x:x**3)
        check('duplicate_nonlinear', out*activation==out[:,0]*u.applyfunc(lambda x:x**3)+out[:,1]*u.applyfunc(lambda x:x**3))
        # Actual duplicate affine neuron on a rank-2 history coordinate.
        w=mat(6,1); v=mat(1,4); v2=mat(1,4)
        full=(history*w).applyfunc(lambda x:x**3)*(v+v2)
        compressed=(z*(lift*w)).applyfunc(lambda x:x**3)*(v+v2)
        check('composed_rank_and_neuron',full==compressed)
        # Read from multiple depth writes, with one admitted zero write.
        d0,d1,d2=mat(3,2),mat(3,2),mat(3,2)
        c0,c1,c2=[rng.randint(-3,3) for _ in range(3)]
        check('composed_depth_read',c0*(d0*lift)+c1*(d1*lift)+c2*(d2*lift)==(c0*d0+c1*d1+c2*d2)*lift)
    # Negative controls: nonlinearity and a future-observed zero write.
    check('nonlinear_value_noncommutation', (s.Rational(1,2)*0+s.Rational(1,2)*2)**2 != s.Rational(1,2)*0**2+s.Rational(1,2)*2**2)
    check('zero_write_future_collision', (0,0)[0]==(0,1)[0] and (0,0)[1]!=(0,1)[1])
    # Constructed independent cost factors; never multiply source benchmarks.
    # 4 layers x 6-wide memory x 2 tensors -> one common rank-2 history.
    dense=4*6*2; shared=2
    check('constructed_cache_scalar_ratio', dense//shared==24)
    return dict(checks=counts,total=sum(counts.values()),
                constructed_cache_scalars_per_token=dict(dense=dense,shared=shared,ratio=dense//shared),
                scope='exact symbolic/finite fixture only; excludes weight factors and runtime overhead')

if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True))
