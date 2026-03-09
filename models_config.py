# -*- coding: utf-8 -*-
"""
Qwen3 & Qwen 3.5模型配置文件
定义不同规模的模型参数和配置
"""

QWEN3_MODELS = {
    "0.6B": {
        "model_name": "Qwen3-0.6B",
        "base_model": "../models/Qwen3-0.6B",
        "max_length": 32768,
        "recommended_batch_size": 64,
        # "recommended_lr": 1e-3,
        "recommended_lr": 2e-4,
        "lora_r": 16,
        "lora_alpha": 32,
        "epochs": 2,
        # "target_modules": ""
        "output_dir": "./checkpoints/qwen3_lora_0.6b"
    },
    "0.8B": {
        "model_name": "Qwen3.5-0.8B",
        "base_model": "../models/Qwen3.5-0.8B",
        "max_length": 32768,
        "recommended_batch_size": 64,
        # "recommended_lr": 1e-3,
        "recommended_lr": 2e-4,
        "lora_r": 16,
        "lora_alpha": 32,
        "epochs": 2,
        "output_dir": "./checkpoints/qwen3_5_lora_0.8b"
    },
    "1.7B": {
        "model_name": "Qwen3-1.7B",
        "base_model": "../models/Qwen3-1.7B",
        "max_length": 32768,
        "recommended_batch_size": 32,
        "recommended_lr": 1e-4,
        "lora_r": 24,
        "lora_alpha": 48,
        "epochs": 2,
        "output_dir": "./checkpoints/qwen3_lora_1.7b"
    },
    "2B": {
        "model_name": "Qwen3.5-2B",
        "base_model": "../models/Qwen3.5-2B",
        "max_length": 32768,
        "recommended_batch_size": 24,
        "recommended_lr": 7e-4,
        "lora_r": 24,
        "lora_alpha": 48,
        "epochs": 2,
        "output_dir": "./checkpoints/qwen3_5_lora_2b"
    },
    "4B": {
        "model_name": "Qwen3.5-4B",
        "base_model": "../models/Qwen3.5-4B",
        "max_length": 32768,
        "recommended_batch_size": 16,
        "recommended_lr": 5e-4,
        "lora_r": 32,
        "lora_alpha": 64,
        "output_dir": "./checkpoints/qwen3_5_lora_4b"
    },
}

MODEL_PATHS = {
    "lora": {
        "0.6B": "./checkpoints/qwen3_lora_0.6b_final",
        "0.8B": "./checkpoints/qwen3_5_lora_0.8b_final",
        "1.7B": "./checkpoints/qwen3_lora_1.7b_final",
        "2B": "./checkpoints/qwen3_5_lora_2b_final",
        "4B": "./checkpoints/qwen3_5_lora_4b_final",
    }
}