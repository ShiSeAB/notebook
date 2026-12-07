# GRPO

学习视频：[图解deepseek的grpo原理、以debug形式阅读grpo的源码](https://www.bilibili.com/video/BV1wFNCehERn/?share_source=copy_web&vd_source=8bc4361a58e512a692f8a4f137f4154d)

公式(来自 DeepSeek-R1)：

![image-20250816162811226](./GRPO.assets/image-20250816162811226.png)

## Completions

Group 意指：同一个问题（prompt 长度要一致，短的 prompt 需要填充），输入 policy model 生成多个回答（回答数量由 rollout 参数决定），形成组。如图，两个问题，分别生成 8 个回答，2 个 group，共 16 个 responses：

![image-20250816160310494](./GRPO.assets/image-20250816160310494.png)

## Advantage computation

不再使用 GAE 计算优势，减少了一个 value model 的加载。如图，将每个 group 中的 responses 输入 reward model，得到各自奖励 $r_i$，计算平均值 $mean$，将每个 response 的奖励标准化为 $\frac{r_i-mean}{std}$

![image-20250816160729023](./GRPO.assets/image-20250816160729023.png)

##  KL 散度计算

首先将 prompt+response 分别输入 policy model 和 reference model 以获取相应 token 的 logits

![image-20250816162430427](./GRPO.assets/image-20250816162430427.png)

然后根据公式计算：

![image-20250816162516493](./GRPO.assets/image-20250816162516493.png)

![image-20250816162829322](./GRPO.assets/image-20250816162829322.png)

最后对比一下 PPO 与 GRPO 的区别，PPO 需要 value model 以计算 GAE 评估状态优势，而 GRPO 通过 Group Computation 来计算优势：

![image-20250524172602335](./GRPO.assets/image-20250524172602335.png)

## 缺点

![image-20260212212505881](./GRPO.assets/image-20260212212505881.png)

1. stdev “upweights too easy or hard questions” ： 当标准差很小时，会放大优势；很大时则缩小优势；这导致了训练的不稳定
2. length bias：当模型知道自己能回答正确，则减小回答长度，以最大化公式；模型觉得自己不能回答正确时，增长回答的长度，以最大化公式



## case study

### Deepseek-R1

流程：

![image-20260214142245392](./GRPO.assets/image-20260214142245392.png)

- RL 阶段使用 RLVR
- 在 reasoning RL 阶段后，引入 SFT/RLHF 以增强模型指令遵循能力，从而符合人类偏好
  - SFT 阶段所用数据：1. Reasoning data – non-verifiable tasks (‘write a proof of X’), use V3 as a judge (600k). 2. Non-reasoning data – V3 SFT dataset (200k)
  - RLHF 阶段：V3 RLHF pipeline. Still uses GRPO (for RLHF)



### Kimi K1.5

值得注意的是报告中的 RL infra 构建。RL 训练存在如下问题：

![image-20260214144409680](./GRPO.assets/image-20260214144409680.png)

所以 moonshot 研发了如下架构以混合部署训练（NVDIA megatron-LM）与推理（vllm），其中 megatron sidebar 和 vLLM sidebar 通过 Checkpoint engine 快速传递权重：

![image-20260214152406644](./GRPO.assets/image-20260214152406644.png)

### Qwen3

pipeline: 

![image-20260214152959378](./GRPO.assets/image-20260214152959378.png)

new stuff: Thinking Mode Fusion, 从而控制 cot 的长度

![image-20260214153059952](./GRPO.assets/image-20260214153059952.png)

并且可以通过添加 `</think>` 来终止思考。

