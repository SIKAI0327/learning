# pytorch
普通学习：通过确切的规则约束，从而通过输入得出输出

机器学习：通过给出的示例学习，即样本训练（机器学习里通过神经网络neural network），从而通过输入得出输出

静态计算图：按照顺序定义每一步  

（1）只能中断运行，再重新编写，即不具备热更新
（2）不能单独测试，必须要完整的结构才可运行
（3）只能处理固定格式
（4）问题指向不明确

神经网络的模块构建
神经元的工作原理：本质是数学单元（有两个参数的线性方程）  权重（weight），偏置（bias）

output=w*input + b

神经元的工作就是计算最完美的参数（w，b），寻找最优参数即”学习“

权重和偏置即模型参数（parameters），先随机，然后通过微积分判断w，b的随机变化方向。

引入多个参数，仍然是作为一个线性方程：

以送餐为例，引入weather，distance，time_of_day为变量

time = w1*distance + w2*weather + w3*time_of_day + b

神经网络：神经元与神经元连接，一层就是一组接收相同输入的神经元

![img.png](img.png)

中间那一层神经元被称为隐藏层（hidden layer），因为无法直接设置或看到数值

还可以通过把一层隐藏层的输出连接作为下一层的输入，构建多重神经网络。

inference，用训练好的模型对未知数据进行预测的过程。

ML管道 机器学习流水线
1. data ingestion（数据捕捉） 但是随着时间的变化，数据的结构不同，因此需要清洗数据
2. data prep 清晰，转换，整理数据格式 ->修复错误，补全数据，构建新特征
3. model building 输出结构，以及合适的框架（1）选择多少神经元（2）神经元以及各层之间的连接（3）输入哪些类型的层
4. training 通过训练参数控制学习速度，如何去改进误差，如何衡量预测误差
5. evaluation 评估和测试  用测试集验证
6. deployment 部署

ci：持续整合（将代码合并，并自动化建立测试来发现错误）
cd：持续交付（将通过测试的代码自动化部署到环境）

不能先进行归一化再切分数据。特征归一化是指通过运算（min-max缩放或标准化）计算出数据的最大最小值，均值或标准差等

而再这个过程前，没有切分数据，会将测试集的数据引入。因此要先切分数据，再独立归一化。

张量：模型能理解的数据容器

batch批次（存储着多个样本的一个单位，样本中又会有不同的数值即特征）

## 构建第一个神经网络 int[1-3]

sequential是一个容器 按顺序将数据传递到各层

```python
model = nn.Sequential(nn.Linear(1,1))
# 前一个1代表接受一个输入，第二个代表输出一个
```

模型model的学习工具
1. loss function损失函数
2. optimizer 优化器（在得到梯度后，调整修改模型参数）

```python
loss_function = nn.MSELoss() #均方误差损失函数（衡量预测的准确或偏差）
optimizer = optim.SGD(model.parameters(,lr=0.01))#优化器SGD 随机梯度下降法（确定调整权重和偏置的方向以减少误差） lr学习率即调整的幅度 
```

一个完整的training_loop
```python
#完整的trainingloop
for epoch in range(500):
    optimizer.zero_grad()
    #清除上次训练的参数
    outputs = model(inputs)
    #将输入通过model得出输出，预测结果
    loss = loss_function(outputs, times)
    #将预测结果与真实值对比，计算损失
    loss.backward()  #反向传播
    #计算如何调整权重和偏置以减小误差
    optimizer.step()
    #执行所有的参数调整，利用优化器
```

---

## 引入非线性model，即曲线model  int[4]：
1. 纯线性变换  构建hidden layer隐藏层（最简化：不同权重偏置的两个神经元由同一输入，将输出结果传递给下一个输出神经元，将两个输出合并得出预测值）
2. 非线性激活函数 （对每个神经元逐个应用激活函数）
![alt text](image.png)
```python
# nn.ReLu  来拟合曲线
model = nn.Sequential(nn.Linear(1,1),nn.Relu())
```
将负数（negative values）都变为0，正数（positive values）则不变

```python
nn.Sigmoid
```
将输出压缩到0-1之间

```python
nn.Tanh
```
将数值映射到-1-1之间

**projecet_1**
***根据学习时长预测完成情况***


