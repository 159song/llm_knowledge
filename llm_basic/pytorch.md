# PyTorch 常用命令与方法总结

## 1. 基础操作

```python
# 导入PyTorch主库
import torch
# 导入神经网络模块
import torch.nn as nn
# 导入优化器模块
import torch.optim as optim
```

## 2. 张量操作

```python
## 创建张量
torch.tensor([1, 2, 3])  # 从列表创建张量
torch.zeros((2, 3))      # 创建全0张量
torch.ones((2, 3))       # 创建全1张量
torch.randn((2, 3))      # 创建正态分布随机张量
torch.arange(0, 10, 2)   # 创建等差序列张量

## 张量属性
tensor.shape             # 张量形状
tensor.dtype             # 数据类型
tensor.device            # 所在设备（CPU/GPU）

## 张量变换
tensor.view(2, 3)        # 改变形状但共享内存
tensor.reshape(2, 3)     # 改变形状，可能分配新内存
tensor.permute(1, 0)     # 交换维度
tensor.transpose(0, 1)   # 转置
tensor.squeeze()         # 去除维度为1的轴
tensor.unsqueeze(dim=0)  # 增加新维度

## 张量拼接
torch.cat([a, b], dim=0) # 沿指定维拼接
torch.stack([a, b], dim=0) # 新增一维后拼接

## 张量运算
torch.add(a, b)          # 元素加法
torch.mul(a, b)          # 元素乘法
torch.matmul(a, b)       # 矩阵乘法
torch.mm(a, b)           # 仅2D矩阵乘法
torch.sum(a, dim=0)      # 求和
torch.mean(a)            # 求均值
torch.max(a)             # 最大值
torch.min(a)             # 最小值
```

## 3. 自动求导

```python
x = torch.tensor([2.0, 3.0], requires_grad=True)  # 创建可求导张量
y = x ** 2 + 3 * x                               # 构建计算图
z = y.sum()                                      # 聚合为单一标量
z.backward()                                     # 反向传播，计算梯度
print(x.grad)                                    # 查看梯度
```

## 4. 神经网络模块

```python
class Net(nn.Module):                  # 定义自定义神经网络
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 5)     # 添加全连接层
    def forward(self, x):
        return self.fc(x)              # 前向传播

model = Net()                         # 实例化模型
```

## 5. 损失函数

```python
loss_fn = nn.CrossEntropyLoss()        # 定义交叉熵损失函数
loss = loss_fn(output, target)         # 计算损失
```

## 6. 优化器

```python
optimizer = optim.Adam(model.parameters(), lr=1e-3) # 定义Adam优化器
optimizer.zero_grad()                               # 梯度清零
loss.backward()                                    # 反向传播
optimizer.step()                                   # 更新参数
```

## 7. 数据加载

```python
dataset = MyDataset(data)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
from torch.utils.data import DataLoader, Dataset  # 导入数据加载相关模块

# 自定义数据集
class MyDataset(Dataset):
    def __init__(self, data):
        self.data = data              # 保存数据
    def __len__(self):
        return len(self.data)         # 返回数据集大小
    def __getitem__(self, idx):
        return self.data[idx]         # 获取单个样本

dataset = MyDataset(data)              # 实例化数据集
dataloader = DataLoader(dataset, batch_size=32, shuffle=True) # 创建数据加载器

for batch in dataloader:              # 遍历批次数据
    ...
```

## 8. GPU 操作

```python
# 检查GPU是否可用
torch.cuda.is_available()
# 张量/模型转移到GPU
tensor = tensor.cuda()
model = model.cuda()
# 多GPU训练
model = nn.DataParallel(model)
```

## 9. 保存与加载模型

```python
# 保存模型参数到文件
torch.save(model.state_dict(), 'model.pth')
# 从文件加载模型参数
model.load_state_dict(torch.load('model.pth'))
```

## 10. 其他常用方法

```python
# 设置随机种子，保证结果可复现
torch.manual_seed(42)
# 停止梯度计算（如推理阶段）
with torch.no_grad():
    ...
# 张量转为numpy数组
tensor.numpy()
# numpy数组转为张量
torch.from_numpy(np_array)
```

---

如需更详细用法，可查阅[PyTorch官方文档](https://pytorch.org/docs/stable/index.html)。
