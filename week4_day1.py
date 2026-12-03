import torch
import torch.nn as nn

class AddNorm(nn.Module):
    def __init__(self, normalized_shape, dropout=0.1):
        super().__init__()
        self.layer_norm=nn.LayerNorm(normalized_shape)#normalized_shape通常是embed_dim

        self.dropout=nn.Dropout(dropout)#随即丢弃神经元防过拟合

    def forward(self,x,sublayer_output):
        #x是原来的输入，sublayer_output是attention或者ffn的输出
        residual_output=x+sublayer_output#残差链接
        residual_output=self.dropout(residual_output)#经过dropout
        return residual_output


if __name__=="__main__":
    d_model=8
    add_norm=AddNorm(d_model)

    x=torch.randn(2,3,8)
    attn_ouput=torch.randn(2,3,8)
    out=add_norm(x,attn_ouput)
    print("AddNorm的输出形状：",out.shape)
