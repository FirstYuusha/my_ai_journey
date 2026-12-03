import torch
import torch.nn as nn
import math

#每句话的第几个位置，和哪句话无关
class PositionalEncoding(nn.Module):
    def __init__(self,d_model,max_len=64):
        super().__init__()
        self.max_len=max_len
        #空表（maxlen，c）
        pe=torch.zeros(max_len,d_model)#制造（maxlen，d——maodel）的空矩阵，里面全是0
        #(maxlen,1),每行一个位置编号
        pos=torch.arange(0,max_len).unsqueeze(1)#造一个从0到max-1的序列，unsequeeze把一维向量变成二维列向量（64，1），索引为1的位置增加一个维度
        #i=c/2
        i=torch.arange(0,d_model,2)#从0到d_model-1序列，步长为2，也就是说是（0，2，4，6，8，10，12，14.。。。。）
        expo=-(math.log(10000)*i/d_model)
        f=torch.exp(expo)#形状是【32】
        pe[:,0::2]=torch.sin(pos*f)#从0开始每间隔1列取索引
        pe[:,1::2]=torch.cos(pos*f)#不需要循环一次性算出来直接填入，一次性选取pe的奇数列
        pe=pe.unsqueeze(0)#加入batch为形状变成（1，64，d_model），进入foward会自动撑开成B T C
        self.register_buffer("pe",pe)#注册buffer进入state_dict,也不能当作普通属性在cpu上，不进入parameters,跟随to（device）

#广播机制两个张量不一致时自动补齐

    def forward(self,x):
        T=x.size(1)#拿到句子的长度，设x为（2，5，8）
        #断言防止越界
        assert T<=self.max_len,"sequence length exceeds max_len"
        pe=self.pe[:, :T]#切成（1，5，8），动态切片当输入只句子长度只有5时只切出前3行（5，8）维度8，和x相加是自动变成1 5 8
        return x+pe

if __name__ =="__main__":
    layer=PositionalEncoding(8,64)
    x=torch.zeros(2,5,8)
    #测试形状
    y=layer(x)
    print(y.shape)
    #测试buffer进入state_dict
    print("pe"in layer.state_dict())
    #无可训练参数
    n=len(list(layer.parameters()))
    print(n)
    #核对
    pe=layer.pe[0]
    print(pe[1,0].item())
    print(math.sin(1.0))

    f1=10000**(-2/8)
    print(pe[1,1].item())
    print(math.cos(1*f1))
    #测试位置0与1不同
    diff=(pe[0]-pe[1])
    print(diff.abs().sum().item())
    #测报错
    #layer(torch.zero(1,65,8))
    #测试不影响梯度
    x2=torch.randn(2,5,8,requires_grad=True)
    layer(x2).sum().backward()
    nz=(x2.grad!=0)
    print(nz.float().mean().item())




