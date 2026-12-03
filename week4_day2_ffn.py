import torch
import torch.nn as nn

class FeedForawrd(nn.Module):
    def __init__(self, d_model,dropout=0.0):
        super().__init__()
        self.fc1=nn.Linear(d_model,4*d_model)
        self.act=nn.GELU()
        self.fc2=nn.Linear(4*d_model,d_model)
        self.drop=nn.Dropout(dropout)

    def forward(self,x):
        h=self.fc1(x)
        h=self.act(h)
        h=self.drop(h)
        return self.fc2(h)