import time
import torch
import torch.nn as nn
from week4_day5 import MiniGPT
from collections import Counter

#读文本，建立词表
text=open("input.txt",encoding="utf-8").read()
counts=Counter(text)
threshold=2
valid_chars=[c for c,count in counts.items()if count>=threshold]
chars=['<UNK>']+sorted(valid_chars)#chars=sorted(set(text)),去重后排序
V=len(chars)#词表大小
print("vocab",V)
print("清洗后vocab",V)
stoi={c:i for i,c in enumerate(chars)}#建立两个词典，把字符影射成数字
itos={i:c for i,c in enumerate(chars)}#把数字映射成字符，enumerate枚举同时拿到下标和元素值
data=torch.tensor([stoi.get(c,stoi['<UNK>']) for c in text],dtype=torch.long)#把text每个字符变成数字id塞进一个tensor里
print(data.shape)
#取一个batch，随机采样
def get_batch(data,B,T):
    #len-T-1，数组下标减一并且起点不能是最后一句话的最后一个字
    ix=torch.randint(0,len(data)-T-1,(B,))#0-(len-T-1)范围内随机生成B个整数，B句话作为一个batch，每句话T个字符，B个随机的起点
    xs=[data[i:i+T]for i in ix]
    ys=[data[i+1:i+1+T]for i in ix]
    return torch.stack(xs),torch.stack(ys)#把刚才的的几个张量叠到一起返回
#训练
if __name__=="__main__":
    B,T=32,64#32句话，64个词
    model=MiniGPT(V,32,T)#32的维度
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    loss_fn=nn.CrossEntropyLoss()
    model.train()
    losses=[]
    for step in range(3000):
        x,y=get_batch(data,B,T)#取数据和label
        logits=model(x)#打分，原始分
        flat=logits.reshape(-1,V)#拉平把前两维度合并
        tgt=y.reshape(-1)#把（32，64）变成（2048）
        loss=loss_fn(flat,tgt)#计算损失
        opt.zero_grad()#清空梯度
        loss.backward()#反向传播
        opt.step()#更新参数
        losses.append(loss.item())
        if step % 50==0:
            print(step,round(loss.item(),3))
#采样
def sample(model,start,n=200):
    model.eval()#
    ids=[stoi[c]for c in start]#把字查字典变成id
    idx=torch.tensor([ids],dtype=torch.long)#便张量

    for _ in range(n):
        cond=idx[:,-T:]#只保留T个字
        logits=model(cond)#算得分
        last=logits[:,-1,:]#只拿最后一个字的预测
        probs=torch.softmax(last,dim=-1)#先总结成百分之
        nxt=torch.multinomial(probs,1)#抽奖
        idx=torch.cat([idx,nxt],dim=1)#把新字接到后面
        out=idx[0].tolist()#拍扁成oython列表
        return "".join(itos[i]for i in out)#查字典，拼接字符串

print(sample(model,"我 "))