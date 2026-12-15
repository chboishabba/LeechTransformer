"""Independent exact-real interval referee for the stored reduced site chart.
CPU rational/integer arithmetic is intentionally offline; not the learner.
Encloses real tanh, not a claim about a GPU library's implementation.
Compare actual native scores against these intervals on the SAME drive word.
No full-connectome reduction or closed-loop equivalence claim.
"""
from fractions import Fraction
import math

class Dyadic:
    def __init__(self,bits=48):
        if type(bits)is not int or not 16<=bits<=128:raise ValueError("precision")
        self.bits=bits;self.s=1<<bits
    def floor(self,x):return x.numerator//x.denominator
    def ceil(self,x):return -self.floor(-x)
    def point(self,x):
        v=Fraction(x)*self.s
        return self.floor(v),self.ceil(v)
    def add(self,a,b):return a[0]+b[0],a[1]+b[1]
    def sub(self,a,b):return a[0]-b[1],a[1]-b[0]
    def mul(self,a,b):
        p=[x*y for x in a for y in b]
        return min(p)//self.s,-((-max(p))//self.s)
    def mat(self,A,x):
        out=[]
        for row in A:
            if len(row)!=len(x):raise ValueError("matrix width")
            v=(0,0)
            for a,b in zip(row,x):v=self.add(v,self.mul(a,b))
            out.append(v)
        return out
    def tanh_point(self,x):
        if x<0:
            a,b=self.tanh_point(-x);return -b,-a
        if x==0:return (0,0)
        # exp(2x) >= 2^(2x) for x>=0. Avoid evaluating huge exp.
        if x>=self.bits*self.s:
            return self.s-1,self.s
        y=Fraction(2*x,self.s);halvings=0
        while y>1:y/=2;halvings+=1
        # exp(y) = sum, remainder <= 2/(N+1)! for 0<=y<=1.
        # Increase N until this error is below our dyadic resolution.
        n=0;term=total=Fraction(1);fact=1
        while Fraction(2,fact*(n+1))>Fraction(1,4*self.s):
            n+=1;fact*=n;term*=y/n;total+=term
        low=self.floor(total*self.s)
        high=self.ceil((total+Fraction(2,fact*(n+1)))*self.s)
        e=(low,high)
        for _ in range(halvings):e=self.mul(e,e)
        # (exp(2x)-1)/(exp(2x)+1) monotonically increases.
        return (self.floor(Fraction(e[0]-self.s,e[0]+self.s)*self.s),
                self.ceil(Fraction(e[1]-self.s,e[1]+self.s)*self.s))
    def tanh(self,a):return self.tanh_point(a[0])[0],self.tanh_point(a[1])[1]
    def vector(self,x):return [self.point(v) for v in x]
    def matrix(self,x):return [self.vector(row) for row in x]

def replay(chart,drives,*,alpha,bits=48,initial=None,operation_budget=5_000_000):
    d=Dyadic(bits);n=len(chart["M"])
    if not n or not drives or not 0<alpha<=1:raise ValueError("trajectory")
    # Charge dense products before opening the independent arithmetic.
    count=sum(sum(len(row) for row in chart[k]) for k in ("M","C","B","R","H","D","P") if k in chart)
    if count*len(drives)>operation_budget:raise ValueError("offline reference operation budget")
    A={k:d.matrix(v) for k,v in chart.items() if k in ("M","C","B","R","H","D","P")}
    if ("D" in A)!=("P" in A):raise ValueError("paired correction")
    if "D" in A and any(v!=(0,0) for row in A["B"] for v in row):raise ValueError("unforced chart")
    z=d.vector([0]*n if initial is None else initial)
    if len(z)!=n:raise ValueError("initial state")
    a=d.point(alpha);leak=d.sub(d.point(1),a)
    def add(x,y):
        if len(x)!=len(y):raise ValueError("vector length")
        return [d.add(p,q) for p,q in zip(x,y)]
    rows=[]
    for u in drives:
        u=d.vector(u)
        p=[d.tanh(t) for t in add(d.mat(A["C"],z),d.mat(A["B"],u))]
        v=d.mat(A["M"],p)
        if "D" in A:
            w=d.mat(A["D"],z)
            correction=[d.sub(d.tanh(t),d.tanh(s)) for t,s in zip(add(w,u),w)]
            v=add(v,d.mat(A["P"],correction))
        z=add([d.mul(leak,t) for t in z],[d.mul(a,t) for t in v])
        R=d.mat(A["R"],z);H=d.mat(A["H"],z)
        winners=[i for i,p in enumerate(R) if all(i==j or p[0]>q[1] for j,q in enumerate(R))]
        rows.append(dict(state=z,motor=R,readback=H,strict_winner=winners[0] if winners else None))
    return dict(bits=bits,scale=d.s,records=rows,operation_budget=operation_budget)

def compare_native(reference,native):
    """Actual observed native motor/readback words, not simulated GPU rounding.
    Exact rational bounds on difference from the ideal stored site chart.
    """
    s=reference["scale"];rows=reference["records"]
    if len(rows)!=len(native):raise ValueError("same word")
    result=[]
    for r,v in zip(rows,native):
        y=v["motor"];h=v["readback"]
        if len(y)!=len(r["motor"]) or len(h)!=len(r["readback"]):raise ValueError("port layout")
        def error(x,box):
            return max((max(abs(Fraction(t)-Fraction(lo,s)),abs(Fraction(t)-Fraction(hi,s)))
                        for t,(lo,hi) in zip(x,box)),default=Fraction(0))
        i=max(range(len(y)),key=lambda j:y[j])
        em=error(y,r["motor"]);eh=error(h,r["readback"])
        result.append(dict(action_paid=r["strict_winner"]==i,
            motor_error_upper=[em.numerator,em.denominator],
            readback_error_upper=[eh.numerator,eh.denominator],
            native_winner=i,ideal_strict_winner=r["strict_winner"]))
    return result
