# -*- coding: utf-8 -*-
"""
Qwen3-LoRA 通用训练脚本（Unsloth 专用版）
支持 0.6B、0.8B、1.7B、2B、4B 五种规模的模型
仅支持 Unsloth 微调流程
"""

import argparse
import os
import torch
from typing import List, Tuple, Dict, Any
import warnings
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score
from datasets import Dataset
import re

# Unsloth 核心导入
from unsloth import FastLanguageModel, is_bfloat16_supported
from transformers import (
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

from base_model import BaseQwenModel
from models_config import MODEL_PATHS, QWEN3_MODELS

warnings.filterwarnings("ignore")
import transformers
transformers.logging.set_verbosity_error()

class Qwen3_LoRAUniversal(BaseQwenModel):
    """通用 Qwen3家族-LoRA 模型（Unsloth 专用）"""
    
    def __init__(self, model_size: str = "0.8B", load_in_4bit: bool = False):
        if model_size not in QWEN3_MODELS:
            raise ValueError(f"不支持的模型大小: {model_size}")
            
        super().__init__(f"Qwen3-{model_size}-LoRA-Unsloth")
        self.model_size = model_size
        self.config = QWEN3_MODELS[model_size]
        self.model_name_hf = self.config["base_model"]
        self.load_in_4bit = load_in_4bit
        
        self.tokenizer = None
        self.model = None  # Unsloth 优化后的模型
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.is_trained = False
        
    def _load_base_model(self):
        """使用 Unsloth 加载基础模型"""
        print(f"【Unsloth】加载 {self.model_size} 基础模型: {self.model_name_hf}")
        
        print(f"✓ 使用本地模型: {self.model_name_hf}")
        # Unsloth 标准加载流程，只加载本地模型  
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.model_name_hf,
            max_seq_length=512,  # 根据任务调整
            dtype=None,  # 自动检测：float16 / bfloat16
            load_in_4bit=self.load_in_4bit,  # 4-bit 量化节省显存
            local_files_only=True,            # 强制仅使用本地文件
        )
        
        # 设置 pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            
        print(f"✓ {self.model_name_hf} 基础模型加载成功（Unsloth 优化）")
    
    # def _create_instruction_data(self, data: List[Tuple[str, int]]) -> Dataset:
    #     """创建指令格式的训练数据"""
    #     instructions = []
        
    #     for text, label in data:
    #         sentiment = "正面" if label == 1 else "负面"
    #         instruction = f"请分析以下微博文本的情感倾向，回答'正面'或'负面'。\n\n文本：{text}\n\n情感："
    #         response = sentiment
    #         full_text = f"{instruction}{response}{self.tokenizer.eos_token}"
            
    #         instructions.append({
    #             "instruction": instruction,
    #             "response": response,
    #             "text": full_text
    #         })
        
    #     return Dataset.from_list(instructions)
    
    def _create_instruction_data(self, data: List[Tuple[str, int]]) -> Dataset:
        """创建指令格式的训练数据（优化版：Chat 模板 + 掩码）"""
        instructions = []
        
        for text, label in data:
            sentiment = "正面" if label == 1 else "负面"
            # 清洗微博噪声
            text = re.sub(r'http\S+|www\S+', '', text)          # 移除 URL
            text = re.sub(r'@\S+', '', text)                     # 移除 @提及
            text = re.sub(r'\[[\u4e00-\u9fa5a-zA-Z0-9]+\]', '', text)  # 移除 [表情] 标记
            text = re.sub(r'\s+', ' ', text).strip()             # 合并多余空格
            # 移除微博特有的表情符标记
            text = re.sub(r'\[[\u4e00-\u9fa5]+\]', '', text)
            # 移除 URL 和 @提及
            text = re.sub(r'http\S+|@\S+', '', text).strip()

            # ✅ 使用标准对话格式
            messages = [
                {"role": "system", "content": "你是一个情感分析助手。请分析文本情感，仅回答'正面'或'负面'。"},
                {"role": "user", "content": f"请分析以下微博文本的情感倾向。\n\n文本：{text}\n\n情感："},
                {"role": "assistant", "content": sentiment}
            ]
            
            # ✅ 应用 Chat 模板（自动处理特殊 token 和 EOS）
            full_text = self.tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=False  # 训练时需要包含 assistant 回复
            )
            
            instructions.append({
                "text": full_text,
                "label": sentiment  # 仅用于后续可能的验证，训练时可移除
            })
        
        return Dataset.from_list(instructions)
    
    def _tokenize_function(self, examples):
        """分词函数"""
        return self.tokenizer(
            examples["text"],
            # text=examples["text"],
            truncation=True,
            # padding="max_length",
            padding=False,  # ✅ 启用动态填充
            max_length=300,
            return_tensors=None,
            # images=None,
            # video=None,
        )
    
    def _setup_lora(self, **kwargs):
        """使用 Unsloth 配置 LoRA"""
        lora_r = kwargs.get('lora_r', self.config['lora_r'])
        lora_alpha = kwargs.get('lora_alpha', self.config['lora_alpha'])
        # lora_dropout = kwargs.get('lora_dropout', 0.05)
        lora_dropout = kwargs.get('lora_dropout', 0)
        # target_modules = kwargs.get('target_modules', 
        #                           ["q_proj", "k_proj", "v_proj", "o_proj", 
        #                            "gate_proj", "up_proj", "down_proj"])  # Qwen3.5 推荐，需要这多层吗？
        target_modules = ["q_proj", "k_proj", "v_proj"]

        # Unsloth LoRA 配置（关键步骤）
        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=lora_r,
            target_modules=target_modules,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            use_gradient_checkpointing="unsloth",  # Unsloth 优化显存
            random_state=3407,
            use_rslora=False,
            loftq_config=None,
        )
        
        # 统计参数
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"✓ Unsloth LoRA 配置完成 (r={lora_r}, α={lora_alpha},dropout={lora_dropout}, target_modules={target_modules})")
        print(f"  总参数: {total_params:,} | 可训练参数: {trainable_params:,}")
        print(f"  可训练比例: {trainable_params/total_params*100:.2f}%")
    
    def train(self, train_data: List[Tuple[str, int]], **kwargs) -> None:
        """训练模型（Unsloth 全流程）"""
        print(f"【开始训练】{self.model_name_hf}-LoRA（Unsloth 优化）")
        
        # 1. 加载基础模型
        self._load_base_model()
        
        # 2. 配置 LoRA
        self._setup_lora(**kwargs)
        
        # 3. 解析超参数
        num_epochs = kwargs.get('num_epochs', 3)
        # batch_size = kwargs.get('batch_size', self.config['recommended_batch_size'] // 2)
        batch_size = kwargs.get('batch_size', self.config['recommended_batch_size'] )
        learning_rate = kwargs.get('learning_rate', self.config['recommended_lr'])
        output_dir = kwargs.get('output_dir', f'./models/qwen3_lora_{self.model_size.lower()}_unsloth')
        
        print(f"超参数: epochs={num_epochs}, batch_size={batch_size}, lr={learning_rate},output_dir={output_dir}")
        
        # 4. 数据预处理
        train_dataset = self._create_instruction_data(train_data)
        tokenized_dataset = train_dataset.map(
            self._tokenize_function,
            batched=True,
            remove_columns=train_dataset.column_names
        )
        
        # 显示训练数据示例
        # print("\ntrain_dataset:",tokenized_dataset[0]['text'])

        # 5. 训练配置（Unsloth 推荐参数）
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=2,
            learning_rate=learning_rate,
            lr_scheduler_type="cosine",  # Unsloth 推荐
            warmup_steps=10,
            logging_steps=10, # 打印频率
            save_steps=100,
            save_total_limit=20,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            optim="adamw_8bit",  # Unsloth 优化优化器
            seed=3407,
            report_to=["swanlab"],  # 可选监控
            # report_to=["none"],  
        )
        
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
            # padding=True,  # ✅ 启用动态填充
        )
        
        # 6. 初始化 Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=data_collator,
        )
        
        # 7. 开始训练
        print("【训练启动】Unsloth 加速微调中...")
        trainer.train()
        # trainer.train(resume_from_checkpoint = True)
        
        # 8. 保存模型
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        self.is_trained = True
        print(f"✓ {self.model_name_hf}-LoRA 训练完成（Unsloth）")
    
    def _extract_sentiment(self, generated_text: str, instruction: str) -> int:
        """从生成文本中提取情感标签"""
        response = generated_text[len(instruction):].strip().lower()
        if "正面" in response or "positive" in response:
            return 1
        elif "负面" in response or "negative" in response:
            return 0
        return 0  # 默认负面
    
    def predict(self, texts: List[str],desc_text=None) -> List[int]:
        """批量预测"""
        if self.model is None:
            raise ValueError("模型未加载，请先调用 load_model() 或 train()")
        
        # Unsloth 推理模式
        FastLanguageModel.for_inference(self.model)
        
        predictions = []
        tqdm_desc = desc_text if desc_text is not None else f"{self.model_name_hf} 预测中"
        with torch.no_grad():
            for text in tqdm(texts, desc=tqdm_desc):
                pred, _ = self.predict_single(text)
                predictions.append(pred)
        
        # 恢复训练模式（如需继续训练）
        FastLanguageModel.for_training(self.model)
        return predictions
    
    def predict_single(self, text: str) -> Tuple[int, float]:
        """单条文本预测"""
        if self.model is None:
            raise ValueError(f"模型 {self.model_name} 尚未初始化")
        
        FastLanguageModel.for_inference(self.model)
        
        instruction = f"请分析以下微博文本的情感倾向，回答'正面'或'负面'。\n\n文本：{text}\n\n情感："
        inputs = self.tokenizer(instruction, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=10,
                do_sample=True,
                temperature=0.1,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        prediction = self._extract_sentiment(generated_text, instruction)
        
        return prediction, 0.8  # 简化置信度
    
    def save_model(self, model_path: str = None) -> None:
        """保存 Unsloth LoRA 模型"""
        if not self.is_trained:
            raise ValueError("模型尚未训练，无法保存")
        
        if model_path is None:
            model_path = MODEL_PATHS["lora"][self.model_size].replace(".pt", "_unsloth")
        
        os.makedirs(model_path, exist_ok=True)
        
        # Unsloth 标准保存
        self.model.save_pretrained(model_path)
        self.tokenizer.save_pretrained(model_path)
        
        print(f"✓ LoRA 模型已保存至: {model_path}")
    
    def load_model(self, model_path: str) -> None:
        """加载 Unsloth LoRA 模型"""
        print(f"【加载模型】Unsloth LoRA: {model_path}")
        
        # 使用 Unsloth 加载微调后的模型
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=512,
            dtype=None,
            load_in_4bit=self.load_in_4bit,
            local_files_only=True,
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        FastLanguageModel.for_inference(self.model)
        self.is_trained = True
        print(f"✓ 模型加载成功: {model_path}")

    def evaluate(self, test_data: List[Tuple[str, int]], max_samples: int = 100) -> Dict[str, float]:
        """简化评估函数"""
        if len(test_data) > max_samples:
            test_data = test_data[:max_samples]
            
        texts = [item[0] for item in test_data]
        true_labels = [item[1] for item in test_data]
        
        predictions = self.predict(texts)
        
        acc = accuracy_score(true_labels, predictions)
        f1 = f1_score(true_labels, predictions, average='binary')
        
        print(f"评估结果 - 准确率: {acc:.4f}, F1: {f1:.4f}")
        return {"accuracy": acc, "f1": f1}


    # 评估先后模型
    def evaluate_before_and_after_finetune(
        self,
        test_data: List[Tuple[str, int]],
        lora_model_path: str,
        max_test_samples: int = 500,
        output_dir: str = None
    ) -> Dict[str, Any]:
        
        """
        评估模型在微调前（原始基础模型）和微调后（LoRA）的性能对比。
        
        Args:
            test_data: 测试数据，格式为 [(text, label), ...]
            lora_model_path: 微调后 LoRA 模型的保存路径
            max_test_samples: 为加速评估，最多使用多少条测试样本,-1表示使用全部数据
        
        Returns:
            包含微调前后评估指标的字典
        """
         # 限制测试集大小以加速
        if len(test_data) > max_test_samples and max_test_samples != -1:
            test_data = test_data[:max_test_samples]
            print(f"为加速评估，仅使用前 {max_test_samples} 条测试样本")  # 原始模型 - 准确率: 0.4880, F1: 0.6074

        texts = [item[0] for item in test_data]
        true_labels = [item[1] for item in test_data]

        # === 阶段1：评估原始基础模型（未微调）===
        print("\n[1/2] 正在评估原始基础模型（未微调）...")
        self._load_base_model()  # 确保加载的是原始模型
        self.lora_model = None   # 清除可能的 LoRA 状态
        # self.model = self.base_model
        self.is_trained = False  # 标记为未训练，强制使用 base_model 推理 

        try:
            pred_before = self.predict(texts,desc_text="原始模型预测中")
            acc_before = accuracy_score(true_labels, pred_before)
            f1_before = f1_score(true_labels, pred_before, average='binary')
            print(f"原始模型 - 准确率: {acc_before:.4f}, F1: {f1_before:.4f}")
        except Exception as e:
            print(f"原始模型评估失败: {e}")
            acc_before, f1_before = 0.0, 0.0
        # exit()
        # === 阶段2：评估微调后的 LoRA 模型 ===
        print("\n[2/2] 正在评估微调后的 LoRA 模型...")
        self.load_model(lora_model_path)  # 加载 LoRA 权重
        pred_after = self.predict(texts,desc_text="LoRA 模型预测中")
        acc_after = accuracy_score(true_labels, pred_after)
        f1_after = f1_score(true_labels, pred_after, average='binary')
        print(f"LoRA 模型 - 准确率: {acc_after:.4f}, F1: {f1_after:.4f}")

        # === 输出对比结果 ===
        print("\n" + "="*50)
        print("📊 微调前后性能对比:")
        print(f"{'指标':<10} {'原始模型':<12} {'LoRA 微调后':<12} {'提升'}")
        print("-" * 50)
        print(f"{'准确率':<10} {acc_before:<12.4f} {acc_after:<12.4f} {acc_after - acc_before:+.4f}")
        print(f"{'F1 分数':<10} {f1_before:<12.4f} {f1_after:<12.4f} {f1_after - f1_before:+.4f}")
        print("="*50)

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            report_path = os.path.join(output_dir, "evaluation_report.txt")
            with open(report_path, "w") as f:
                f.write(f"{self.model_name_hf} 微调评估报告\n")
                f.write("📊 微调前后性能对比:\n")
                f.write(f"{'指标':<10} {'原始模型':<12} {'LoRA 微调后':<12} {'提升'}\n")
                f.write("-" * 50 + "\n")
                f.write(f"{'准确率':<10} {acc_before:<12.4f} {acc_after:<12.4f} {acc_after - acc_before:+.4f}\n")
                f.write(f"{'F1 分数':<10} {f1_before:<12.4f} {f1_after:<12.4f} {f1_after - f1_before:+.4f}\n")
            print(f"评估报告已保存至: {report_path}")
        
        return {
            "before": {"accuracy": acc_before, "f1": f1_before},
            "after": {"accuracy": acc_after, "f1": f1_after},
            "improvement": {
                "accuracy": acc_after - acc_before,
                "f1": f1_after - f1_before
            }
        }

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Qwen3 家族-LoRA 训练脚本（Unsloth 专用）')
    parser.add_argument('--model_size', type=str, choices=['0.6B', '0.8B', '1.7B', '2B', '4B'], help='模型规模')
    parser.add_argument('--model_path', type=str, help='模型保存路径')
    parser.add_argument('--epochs', type=int, default=2, help='训练轮数')
    parser.add_argument('--batch_size', type=int, help='批大小')
    parser.add_argument('--learning_rate', type=float, help='学习率')
    parser.add_argument('--lora_r', type=int, default=16, help='LoRA 秩')
    parser.add_argument('--max_samples', type=int, default=0, help='最大训练样本数')
    parser.add_argument('--eval_only', action='store_true', help='仅评估模式')
    parser.add_argument('--no_4bit', action='store_true', help='禁用 4-bit 量化')
    
    args = parser.parse_args()
    
    # 模型选择
    if not args.model_size:
        print("\n请选择模型:")
        print("1) Qwen3 0.6B  2) Qwen3.5 0.8B  3) Qwen3 1.7B 4) Qwen3 2B 5) Qwen3 4B")
        choice = input("输入选项 (1/2/3/4/5): ").strip()
        args.model_size = {'1': '0.6B', '2': '0.8B', '3': '1.7B', '4': '2B', '5': '4B'}.get(choice, '0.8B')
    
    os.makedirs('./models', exist_ok=True)
    
    # 初始化模型
    model = Qwen3_LoRAUniversal(
        model_size=args.model_size,
        load_in_4bit=not args.no_4bit
    )
    
    model_path = args.model_path or MODEL_PATHS["lora"][args.model_size].replace(".pt", "_unsloth")
    
    if args.eval_only:
        # 评估模式
        print(f"【评估模式】加载模型: {model_path}")
        # model.load_model(model_path)
        
        _, test_data = BaseQwenModel.load_data()
        model.evaluate_before_and_after_finetune(test_data, model_path, max_test_samples=-1,output_dir="results")
        
    else:
        # 训练模式
        train_data, test_data = BaseQwenModel.load_data()
        
        if args.max_samples > 0:
            train_data = train_data[:args.max_samples]
            print(f"✓ 使用 {len(train_data)} 条样本训练")
        
        # 训练参数
        train_kwargs = {
            'num_epochs': args.epochs,
            'lora_r': args.lora_r,
        }
        if args.batch_size:
            train_kwargs['batch_size'] = args.batch_size
        if args.learning_rate:
            train_kwargs['learning_rate'] = args.learning_rate
        
        # 执行训练
        model.train(train_data, **train_kwargs)
        
        # 保存模型
        model.save_model(model_path)
        
        # 快速验证
        print(f"\n【预测示例】{model.model_name_hf}-LoRA:")
        test_texts = [
            "今天天气真好，心情很棒",
            "这部电影太无聊了，浪费时间",
            "哈哈哈，太有趣了"
        ]
        for text in test_texts:
            pred, conf = model.predict_single(text)
            sentiment = "正面" if pred == 1 else "负面"
            print(f"文本: {text}\n预测: {sentiment} (置信度: {conf:.2f})\n")
        
        # 评估
        print("【模型评估】")
        model.evaluate(test_data[:100])


if __name__ == "__main__":
    main()