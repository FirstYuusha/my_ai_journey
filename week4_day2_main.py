import torch.nn as nn
import torch
from week4_day2_ffn import FeedForawrd

ffn=FeedForawrd(8)
print(ffn(torch.randn(2,5,8)).shape)#2个batch，5个词，8维
print(ffn(torch.randn(3,8)).shape)#nn.linear只作用于最后一维，（3，8）进去（3，32）出
print(sum(p.numel()for p in ffn.parameters()))#552

x=torch.randn(3,8,requires_grad=True)
ffn(x).sum().backward()
print(x.grad.shape)#(3,8)
print(ffn.fc1.weight.grad.shape)#(32,8)
print((x.grad!=0).float().mean().item())#1.0