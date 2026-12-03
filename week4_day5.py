import math
import torch
import torch.nn as nn
from week4_day3 import Block
from week4_day4 import PositionalEncoding

#mask
class CausalSelfAttention(nn.Module):
    def __init__(self,d_model,ctx=64):
        super().__init__()
        self.qkv=nn.Linear(d_model,3*d_model)
        self.proj=nn.Linear(d_model,d_model)#wo
        mask=torch.tril(torch.ones(ctx,ctx))#制造一个权为1的矩阵（64，64），保留下三角，右上代表未来的词
        mask=mask.log()#ln1=0,ln0=负无穷，左下变0，右上变负无穷
        mask=mask[None,None]#在最前面增加两个维度，等同于unsqueeze（0）.unsqueenze（0）
        self.register_buffer("mask",mask)

    def forward(self,x):
        B,T,C=x.shape#[B,1,T,C],几句话，几头，T几个词，C一个词几维度
        qkv=self.qkv(x)#多头拆维度
        q,k,v=qkv.split(C,dim=2)

        q=q.view(B,T,1,C).transpose(1,2)#头放词前面
        k=k.view(B,T,1,C).transpose(1,2)
        v=v.view(B,T,1,C).transpose(1,2)

        attn=q@k.transpose(-2,-1)#底层看见前两维一样直接当成循环批次，相当于跑了B*T个矩阵乘法
        attn=attn/math.sqrt(C)#缩放

        attn=attn+self.mask[:,:,:T,:T]#attn+0=attn，attn+无穷=无穷，实现掩盖
        attn=attn.softmax(dim=-1)

        y=attn@v
        y=y.transpose(1,2).contiguous().view(B,T,C)

        return self.proj(y)

class MiniGPT(nn.Module):
    def __init__(self,vocab_size,d_modole=32,ctx=64,n_layer=2,dropout=0.0):
        super().__init__()
        self.ctx=ctx
        self.tok_emb=nn.Embedding(vocab_size,d_modole)#词表到向量，查字
        #位置编码
        self.pos_emb=PositionalEncoding(d_modole,ctx)

        self.blocks=nn.ModuleList([Block(CausalSelfAttention(d_modole,ctx),d_modole,dropout)for _ in range(n_layer)])

        self.ln_f=nn.LayerNorm(d_modole)
        self.head=nn.Linear(d_modole,vocab_size,bias=False)#把假设32维向量，变成对整个词表每个词的打分，认字

        #绑权重
        self.head.weight=self.tok_emb.weight#让查字和认字的字典唯一
        #初始化
        self.apply(self._init_weights)

    def _init_weights(self,module):
        if isinstance(module,nn.Linear):
            torch.nn.init.normal_(module.weight,mean=0.0,std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module,nn.Embedding):
            torch.nn.init.normal_(module.weight,mean=0.0,std=0.02)



    def forward(self,idx):
        x=self.tok_emb(idx)
        x=self.pos_emb(x)
        for blk in self.blocks:x=blk(x)
        x=self.ln_f(x)#再次ln保证数值稳定
        logits=self.head(x)
        return logits


if __name__ =="__main__":
    V,C,T=65,32,64
    m=MiniGPT(V,C,T,n_layer=2)
    print(m)
    #前向形状
    idx=torch.randint(0,V,(2,8))
    logits=m(idx)
    print(logits.shape)
    #dtype必须是long
    #权重是否绑定
    same=(m.head.weight is m.tok_emb.weight)
    print(same)
    #参数量
    tot=sum(p.numel()for p in m.parameters())
    print(tot)

