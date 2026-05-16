# fedavg-toy-lab

一个用于联邦学习入门教学的最小化 FedAvg 实验工程。项目不依赖联邦学习框架，仅使用 `NumPy` 和 `scikit-learn` 构造合成数据、模拟多个客户端本地训练、服务端参数聚合和全局模型评估。

本项目适合作为本科生/研究生课程中“横向联邦学习基本流程”的动手实验，用于理解：

- 客户端本地训练；
- 服务端模型参数平均；
- IID 与 Non-IID 数据划分差异；
- 客户端数量、本地训练轮数、通信轮次对模型收敛的影响。

> 说明：本项目是教学验证代码，不包含真实网络通信、身份认证、安全聚合或生产级隐私保护机制。

## 1. 工程结构

```text
fedavg-toy-lab/
├── README.md
├── requirements.txt
├── config.py
├── data_utils.py
├── model.py
├── client.py
├── server.py
├── train_fedavg.py
├── plot_results.py
└── results/
```

## 2. 快速开始

```bash
pip install -r requirements.txt
python train_fedavg.py
```

运行后会在终端输出每一轮通信后的测试集准确率，并在 `results/` 目录下保存训练日志。

## 3. 常用参数

```bash
# IID 数据划分
python train_fedavg.py --partition iid

# Non-IID 数据划分
python train_fedavg.py --partition noniid

# 调整客户端数量与通信轮次
python train_fedavg.py --num_clients 8 --rounds 30

# 调整本地训练轮数
python train_fedavg.py --local_epochs 5
```

## 4. 绘制实验曲线

```bash
python plot_results.py --log_path results/history.csv
```

输出文件：

```text
results/accuracy_curve.png
```

## 5. 教学建议

可以围绕以下问题组织课堂实验：

1. IID 与 Non-IID 数据下，FedAvg 收敛速度是否相同？
2. 增加本地训练轮数是否一定能提升全局模型效果？
3. 客户端数量增加后，模型收敛是否更加稳定？
4. 如果只选取部分客户端参与每轮聚合，会发生什么？

## 6. 典型输出

```text
Round 001 | loss=0.6841 | accuracy=0.5900
Round 002 | loss=0.6573 | accuracy=0.7100
Round 003 | loss=0.6268 | accuracy=0.7600
...
```

## 7. 适用范围

本项目主要用于原理学习和教学展示。它刻意避免复杂工程依赖，便于学生直接阅读源码、修改实验参数并观察结果变化。

## 8. 项目声明

**Project Name:** fedavg-toy-lab  
**Project Authors:** Zhi Li, Tianxin Liu, Bingbin Ye  
**Affiliation:** College of Cyber Security, Jinan University  
**作者单位：** 暨南大学网络空间安全学院

This project is developed as a lightweight teaching and hands-on learning tool for understanding the basic workflow of Federated Averaging in federated learning. It is intended for undergraduate and graduate students to conduct simple verification experiments on federated learning principles.

