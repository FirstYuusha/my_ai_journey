import torch
import torch.nn as nn


class FeedForward(nn.Module):
    def __init__(self, d_model, dropout=0.0):
        super().__init__()
        self.fc1=nn.Linear(d_model,4*d_model)#(8，32)的参数矩阵和进来的（个数，8），出来（个数，32）
        self.act=nn.GELU()
        self.fc2=nn.Linear(4*d_model,d_model)
        self.drop=nn.Dropout(dropout)

    def forward(self,x):
        h=self.fc1(x)#(8,32)
        h=self.act(h)#(32,32)
        h=self.drop(h)#(32,32)
        h=self.fc2(h)#(32,8)
        return h


class stubAttn(nn.Module):
    """先用线性顶替真注意力，为了验证block接线"""
    def __init__(self,d_model):
        super().__init__()
        self.proj=nn.Linear(d_model,d_model)

    def forward(self,x):
        return self.proj(x)

class Block(nn.Module):
    """一层transformer=注意力+ffn各带一条残差"""
    def __init__(self, attn,d_model,dropout=0.0):
        super().__init__()
        self.ln1=nn.LayerNorm(d_model)#注意力前的归一化，只归一化最后一位
        self.attn=attn#注意力本体
        self.ln2=nn.LayerNorm(d_model)#ffn前归一化
        self.ffn=FeedForward(d_model,dropout)
        self.drop=nn.Dropout(dropout)
    def forward(self,x):
        #先ln，再注意力
        normed=self.ln1(x)
        attn_out=self.attn(normed)
        attn_out=self.drop(attn_out)
        #残差链接
        x=x+attn_out
        #ln，ffn
        normed=self.ln2(x)
        ffn_out=self.ffn(normed)
        ffn_out=self.drop(ffn_out)
        #残差
        x=x+ffn_out
        return x


if __name__ =="__main__":
    d_model=8
    stub=stubAttn(d_model)#注意力
    block=Block(stub,d_model)
    x=torch.randn(2,5,8)
    print(block(x).shape)#测试形状不变


    normed=block.ln1(x)#测ln轴
    mean_abs=normed.mean(-1)#沿着最后一个维度做平均值
    mean_abs=mean_abs.abs().max()#对自身几个维度做归一化，找所有词中离0最远的
    print(mean_abs.item())

    var=normed.var(-1,unbiased=False)#沿着最后维度做方差
    print(var.mean().item())#方差为1


    #测pre-ln顺序
    diff=block(x+1.0)-block(x)
    print(diff.mean().item())#pre先ln后残差
    #x=x+Attn(LN(x))#ln(x+1)和ln（x）相同但是残差又把1加回去了
    #x=x=FFn(LN(x))



    #测试参数量
    total=sum(p.numel() for p in block.parameters())
    print(total)


    #测试反向联通
    x2=torch.randn(2,5,8,requires_grad=True)
    block(x2).sum().backward()
    print(x2.grad.shape)
    nonzero=(x2.grad!=0)
    print(nonzero.float().mean().item())

    #测试残差联通
    with torch.no_grad():
        stub.proj.weight.zero_()
        stub.proj.bias.zero_()
        block.ffn.fc2.weight.zero_()
        block.ffn.fc2.bias.zero_()
    same=torch.allclose(block(x),x,atol=1e-6)
    print(same)


