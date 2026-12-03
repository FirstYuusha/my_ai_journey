import torch
import torch.nn as nn


# x=torch.randn(3,8)
# W=torch.randn(32,8)
# b=torch.randn(32)
# lin=nn.Linear(8,32)
# y_manual=x@W.transpose(-2,-1)+b
# with torch.no_grad():
#     lin.weight.copy_(W)
#     lin.bias.copy_(b)
# y_official=lin(x)
# is_name=torch.allclose(y_manual,y_official)
# print("是否相等：",is_name)
class FeedForward(nn.Module):
    def __init__(self,d_model):
        super().__init__()
        self.fc1=nn.Linear(d_model,d_model*4)
        self.relu=nn.ReLU()
        self.fc2=nn.Linear(d_model*4,d_model)
    def forward(self,x):
       out=self.fc2(self.relu(self.fc1(x)))
       return out
ffn=FeedForward(8)
total_params=sum(p.numel()for p in ffn.parameters())
print(total_params)

x_test=torch.randn(3,8,requires_grad=True)
out=ffn(x_test)
loss=out.sum()
loss.backward()
print("输入x的梯度形状：",x_test.grad.shape)#x的输入形状是3，8，梯度形状也要是3，8//但是为什么要求输入的梯度呢？？
#有三个作用，第一可解释性，想要知道图像中什么像素点对结果影响最大，计算x的grad，梯度越大关注度越高
#第二，对抗样本攻击，在图片中加什么噪声可以使model承认错误，在x的grad方向加入扰动
#第三，反向验证连通性，最后x的grade形状和输入一样说明联通了
print("第一层权重梯度形状：",ffn.fc1.weight.grad.shape)##Wnew=Wold-l*Wgrad,W的形状是（32，8），梯度形状也需要是（32，8）
