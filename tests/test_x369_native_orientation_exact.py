"""CPU bit-exact differential of the selective shader's limb arithmetic.

This is a reference for the GLSL integer algorithm, not shader execution,
source/native state equality, or physical orientation parity.
"""
import random
import struct
import unittest
from fractions import Fraction

MASK=(1<<32)-1
WORDS=18

def add(a,i,v):
    while v and i<WORDS:
        before=a[i];a[i]=(before+v)&MASK
        v=int(a[i]<before);i+=1
    if v:raise OverflowError("limb capacity")

def product(a,lo,hi,shift):
    i,k=divmod(shift,32)
    if not k:
        add(a,i,lo);add(a,i+1,hi)
    else:
        add(a,i,(lo<<k)&MASK)
        add(a,i+1,((hi<<k)&MASK)|(lo>>(32-k)))
        add(a,i+2,hi>>(32-k))

def limbs(pairs):
    pos=[0]*WORDS;neg=[0]*WORDS
    for u,v in pairs:
        ea=(u>>23)&255;eb=(v>>23)&255
        if ea==255 or eb==255:raise ValueError("nonfinite operand")
        ma=(u&0x7fffff)|(0x800000 if ea else 0)
        mb=(v&0x7fffff)|(0x800000 if eb else 0)
        n=ma*mb
        if n:product(neg if (u^v)&0x80000000 else pos,n&MASK,n>>32,max(ea,1)+max(eb,1)-2)
    return sum((a-b)<<(32*i) for i,(a,b) in enumerate(zip(pos,neg)))

def exact(pairs):
    def f(x):return Fraction(struct.unpack("<f",struct.pack("<I",x))[0])
    return sum((f(a)*f(b) for a,b in pairs),Fraction())*(1<<298)

class NativeOrientationExact(unittest.TestCase):
    def check_pairs(self,pairs):
        self.assertEqual(limbs(pairs),exact(pairs))
    def test_all_exponent_extremes(self):
        edge=[0,1,0x007fffff,0x00800000,0x3f800000,0x7f7fffff,0x80000000,0x80000001,0xff7fffff]
        self.check_pairs([(a,b) for a in edge for b in edge])
        self.check_pairs([(0x7f7fffff,0x7f7fffff)]*768)
        self.check_pairs([(0xff7fffff,0x7f7fffff)]*768)
    def test_cancellation_and_small_residual(self):
        for a in (1,0x00800000,0x3f800000,0x7f7fffff):
            pairs=[(a,a),(a^0x80000000,a)]
            self.check_pairs(pairs)
            self.assertEqual(limbs(pairs),0)
            self.assertEqual(limbs(pairs+[(1,1)]),1)
            self.assertEqual(limbs(pairs+[(0x80000001,1)]),-1)
    def test_seeded_differential(self):
        rng=random.Random(63)
        def bits():
            while True:
                u=rng.getrandbits(32)
                if (u>>23)&255!=255:return u
        for size in (1,2,16,192,384,768):
            for _ in range(16):self.check_pairs([(bits(),bits()) for i in range(size)])
    def test_nonfinite_refused(self):
        for bad in (0x7f800000,0x7fc00000,0xff800000):
            with self.assertRaises(ValueError):limbs([(bad,0)])

if __name__=="__main__":unittest.main()
