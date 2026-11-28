"""Chapter 6's bfloat16 autocast as a speed change on this CPU: AVX2, with no bfloat16 matrix
unit, so every product converts its inputs and computes in float32 anyway."""
from acceptance import accept
from project import Setup

accept("bfloat16 autocast", lambda: Setup(autocast=True), margin=0.05)
