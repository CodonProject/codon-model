from codon.block.param import BoundedTensor
import torch

# A single scalar in [0, 1], initialised at the midpoint of the range, 0.5
a = BoundedTensor.single(bound=(0.0, 1.0))
print(a.shape)          # torch.Size([]), a zero-dimensional scalar
print(float(a.fresh())) # 0.5

# Five values in [-1, 1], all initialised at the midpoint 0
v = BoundedTensor.bounded(5, bound=(-1.0, 1.0))
print(v.shape)          # torch.Size([5])
print(v)

# Involved in arithmetic
x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
y = v + x
print(y)

loss = (y * y).sum()
loss.backward()
print(v.raw.grad)       # the gradient flows back to raw