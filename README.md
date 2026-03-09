
# Qwen3.5-LoRA 微调与情感分析

本项目基于 Qwen3 大语言模型，结合 Unsloth 高效微调框架，实现微博文本情感分析任务。支持 0.8B、2B、4B、1.7B、9B 等多种模型规模，适用于中文情感分类场景。

## 主要功能
- 微调 Qwen3.5 模型（LoRA 低秩适应）
- 支持高效显存优化（4-bit 量化、梯度 offload、flash-linear-attention 加速）
- 数据自动清洗与指令格式化（Chat模板）
- 动态填充与批量分词
- 训练、评估、保存与加载模型
- 快速预测与性能对比
- 支持 swanlab 监控

## 目录结构
```
SentimentAnalysis-Qwen3.5-Fine-tuning/
├── base_model.py                # 基础模型类
├── models_config.py             # 模型路径与参数配置
├── qwen3_lora_universal.py      # 主训练脚本
├── dataset/
│   ├── intro.ipynb              # 数据集说明
│   └── weibo_senti_100k.csv     # 微博情感数据
├── models/
│   └── qwen3.5-0.8b/            # 微调后模型权重
│   └── qwen3.5-1.7b/            # 其他规模模型权重
│   └── qwen3.5-9b/              # 大模型权重
├── unsloth_compiled_cache/      # Unsloth 优化模块
├── requirements.txt             # 依赖包列表
└── README.md                    # 项目说明
```

## 快速开始
1. 安装依赖：
```bash
   conda create -n Log python==3.10 -y
```

   ```bash
   conda activate Log
```

   ```bash
   pip install -r requirements.txt
   ```
2. 下载预训练模型（如需大模型）：
   ```bash
   hf download Qwen/Qwen3.5-9B --local-dir models/qwen3.5-9b
   ```
3. 运行训练脚本：
   ```bash
   python qwen3_lora_universal.py --model_size 0.8B --epochs 2 --batch_size 16 --learning_rate 2e-4
   ```
4. 评估模型：
   ```bash
   python qwen3_lora_universal.py --eval_only --model_size 0.8B
   ```

## 参数说明
- `--model_size`：模型规模（0.8B、1.7B、2B、4B、9B）
- `--epochs`：训练轮数
- `--batch_size`：批大小
- `--learning_rate`：学习率
- `--lora_r`：LoRA 秩
- `--max_samples`：最大训练样本数
- `--eval_only`：仅评估模式
- `--no_4bit`：禁用 4-bit 量化

## 数据说明
- 数据集位于 `dataset/weibo_senti_100k.csv`，包含微博文本及情感标签。
- 支持自动清洗、格式化为指令对话数据。

## 依赖环境
- Python 3.8+
- torch
- transformers
- unsloth
- tqdm
- scikit-learn
- flash-linear-attention
- swanlab

## 高级特性
- 支持显存优化与梯度 offload
- flash-linear-attention 加速（可选）
- 可选 swanlab 监控
- 训练与推理模式自动切换
- 多模型规模灵活切换

## 常见问题
- requirements.txt 中部分包为 conda/rattler 本地安装，正常现象。
- 部分 warning（如 Unsloth patch、transformers 日志）不影响训练和推理。
- 大模型需提前下载权重文件。

## 致谢
- [Qwen3.5](https://github.com/QwenLM/Qwen3)
- [Unsloth](https://github.com/unsloth-ai/unsloth)

---
如有问题欢迎提交 issue 或交流！