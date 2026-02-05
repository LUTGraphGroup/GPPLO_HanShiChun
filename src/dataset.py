import pickle
import sys, os
import json
from functools import partial

import pandas as pd
import random
from tqdm.auto import tqdm
import numpy as np


import torch
from torch.utils.data import Dataset
from torch.utils.data.dataloader import DataLoader
from transformers import AutoTokenizer

sys.path.append(os.path.abspath("src"))
from utils import read_pickle, write_pickle


class DescriptionDataset(Dataset):
    def __init__(self, code_descriptions, tokenizer):
        self.definitions = code_descriptions
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.definitions)

    def __getitem__(self, idx):
        code_description = self.definitions[idx]
        result = self.tokenizer(
            code_description,
            max_length=32,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "idx": idx,
            "input_ids": result["input_ids"][0],
            "attention_mask": result["attention_mask"][0],
        }


class EHRDataset(Dataset):

    def __init__(
        self,
        pkl_file_path,
        tokenizer,
        max_length,
        chunk_size,
        code2idx,
        use_guidance=False,
        code_descriptions=None,
        use_shuffle=False,
        use_synonyms=False,
        code_synonyms=None,
        use_hierarchy=False,
        code_hierarchy=None,
    ):  
        # 加载数据样本
        if pkl_file_path.endswith(".pkl"):
            self.samples = read_pickle(pkl_file_path)
        else:
            raise ValueError("Invalid file format")

        # 保存基本配置参数：分词器、最大长度和分块大小
        self.tokenizer, self.max_length, self.chunk_size = (
            tokenizer,
            max_length,
            chunk_size,
        )
        # 保存疾病编码到索引的映射字典
        self.code2idx = code2idx

        # 保存指导性文本相关的配置标志
        # 是否使用指导性文本
        self.use_guidance = use_guidance
        # 是否打乱编码顺序
        self.use_shuffle = use_shuffle
        # 是否使用编码的同义词
        self.use_synonyms = use_synonyms
        # 是否使用编码的层次结构
        self.use_hierarchy = use_hierarchy
        # 保存疾病编码的描述信息
        self.code_descriptions = code_descriptions

        # 当同时启用指导性文本和同义词功能时处理同义词数据
        # 1.数据完整性保证 ：确保每个疾病编码至少有一个可用的同义词（描述信息）
        # 2.异常情况处理 ：处理了三种可能的情况：
        # 编码有同义词（保留原有同义词）
        # 编码没有同义词（使用描述作为同义词）
        # 编码有同义词但列表为空（添加描述作为同义词）
        if use_guidance and use_synonyms:
            # 初始化同义词字典
            self.code_synonyms = {}
            # 遍历所有编码，确保每个编码至少有一个同义词
            for code in code2idx:
                # 获取当前编码对应的索引
                idx = self.code2idx[code]
                # 获取该编码的描述作为默认同义词
                definition = self.code_descriptions[idx]
                # 检查传入的同义词字典中是否包含当前编码
                if code not in code_synonyms:
                    # 如果不包含，使用描述作为唯一的同义词
                    self.code_synonyms[code] = [definition]
                else:
                    # 如果包含，获取该编码的同义词列表
                    synonyms = code_synonyms[code]
                    # 检查同义词列表是否为空
                    if len(synonyms) == 0:
                        # 如果为空，添加描述作为同义词
                        synonyms.append(definition)
                    # 保存处理后的同义词列表
                    self.code_synonyms[code] = synonyms

        # 当同时启用指导性文本和层次结构功能时处理层次结构数据
        if use_guidance and use_hierarchy:
            # 存储编码的层次结构信息
            self.code_hierarchy: dict[str:str] = code_hierarchy

    def __len__(self):
        # 获取样本数量
        return len(self.samples)

    def __getitem__(self, idx):
        """
        返回数据示例
        {
            "idx": 0,
            "raw_text": "患者男性，65岁，有20年高血压病史，目前血压控制不佳，同时患有2型糖尿病5年。",
            "raw_label": ["I10", "E11"],
            "input_ids": torch.tensor([[101, 3613, 2339, ..., 102]]),  # 形状: (1, 128)
            "attention_mask": torch.tensor([[1, 1, 1, ..., 0]]),  # 形状: (1, 128)
            "num_chunks": 1,
            "offset_mapping": [(0, 1), (1, 2), (3, 4), ...],
            "label": torch.tensor([1, 1, 0, 0]),
            "raw_guideline": "循环系统疾病, 高血压(原发性). 内分泌、营养和代谢疾病, 糖尿病 mellitus 2型.",
            "guidance_input_ids": torch.tensor([[101, 4567, 2345, ..., 102]]),  # 形状: (1, 128)
            "guidance_attention_mask": torch.tensor([[1, 1, 1, ..., 0]]),  # 形状: (1, 128)
            "guidance_num_chunks": 1
        }
        """

        # 获取单个样本
        sample = self.samples[idx]
        dic = {}
        dic["idx"] = idx
        dic["raw_text"] = sample["text"]
        dic["raw_label"] = sample["label"]
        # 添加性别特征
        # dic["gender"] = sample.get("gender", "Unknown")
        dic["gender"] = sample.get("gender")
        # 添加年龄特征（连续年龄值）
        dic["age"] = sample.get("age")
        # print(f"age: {dic['age']}")
        # 添加年龄分层特征
        dic["age_category"] = sample.get("age_category")
        # print(f"age_category: {dic['age_category']}")

        # 预处理文本
        (
            dic["input_ids"],
            dic["attention_mask"],
            dic["num_chunks"],
            dic["offset_mapping"],
        ) = self.preprocess_text(sample["text"])

        # 处理标签
        dic["label"] = self.get_onehot_label(sample["label"])

        # 处理指导性信息（如果启用）
        if self.use_guidance:
            dic["raw_guideline"], (
                dic["guidance_input_ids"],
                dic["guidance_attention_mask"],
                dic["guidance_num_chunks"],
                label_offset_mapping,
            ) = self.get_synthetic_sample(
                sample["label"], self.use_synonyms, self.use_hierarchy
            )
        # print(f"dic: {json.dumps(dic, ensure_ascii=False, indent=2, default=str)}")  # 使用 json.dumps 美化输出
        return dic

    def preprocess_text(self, text):
        """
        text: str
        return: input_ids, attention_mask, num_chunks
            input_ids: (num_chunks, chunk_size)
            attention_mask: (num_chunks, chunk_size)
            num_chunks: int
        """
        # 将文本分词并分块处理
        chunk_size = self.chunk_size
        result = self.tokenizer(
            text,
            padding=False,
            max_length=self.max_length,
            truncation=True,
            add_special_tokens=True,
            return_offsets_mapping=True,
        )
        input_ids, attention_mask = result["input_ids"], result["attention_mask"]
        offset_mapping = result["offset_mapping"]

        num_token = len(input_ids)
        if num_token % chunk_size == 0:
            num_chunk = num_token // chunk_size
        else:
            num_chunk = num_token // chunk_size + 1
        num_chunk = min(num_chunk, self.max_length // chunk_size)
        max_length = num_chunk * chunk_size
        pad_length = max_length - num_token
        input_ids = (
            input_ids + [1] * pad_length
        )  # 1 means padding in roberta's vocabulary
        attention_mask = attention_mask + [0] * pad_length
        return (
            torch.tensor(input_ids).view(num_chunk, chunk_size),
            torch.tensor(attention_mask).view(num_chunk, chunk_size),
            num_chunk,
            offset_mapping,
        )

    def get_onehot_label(self, label):
        """
        将ICD编码列表转换为独热编码格式的标签向量
        
        该函数接收一个疾病编码字符串列表，根据预定义的code2idx映射字典，
        创建一个长度等于所有可能疾病编码数量的零向量，并将对应于输入编码的位置设置为1，
        形成独热编码表示。这是多标签分类任务中的标准标签表示方法。
        
        Args:
            label (list[str]): 包含ICD疾病编码的字符串列表，如["I10", "E11"]
            
        Returns:
            torch.Tensor: 形状为[num_labels]的张量，其中num_labels是所有可能疾病编码的总数
                         对应于输入编码的位置值为1，其余位置值为0
            
        Example:
            # 假设code2idx = {"I10": 0, "E11": 1, "J18": 2}
            >>> get_onehot_label(["I10", "E11"])
            tensor([1., 1., 0.])
        """
        # 创建一个长度为所有可能编码数量的零向量作为初始值
        onehot_label = torch.zeros(len(self.code2idx))
        
        # 遍历输入的每个疾病编码
        for code in label:
            # 跳过空字符串编码（可能的无效数据）
            if code != "":
                # 将疾病编码映射到对应的索引位置
                idx = self.code2idx[code]
                # 将对应位置的值设置为1，表示存在该疾病
                onehot_label[idx] = 1

        # 返回构建好的独热编码标签向量
        return onehot_label

    def get_synthetic_sample(self, codes, use_synonyms=False, use_hierarchy=False):
        """生成疾病编码的指导性文本样本，并对其进行预处理。

        该函数根据给定的疾病编码列表，结合配置的参数（是否使用同义词、是否包含层次结构），
        生成描述性文本，用于为模型提供额外的指导信息。

        Args:
            codes: 疾病编码列表，如 ["I10", "E11"]
            use_synonyms: 布尔值，是否使用编码的同义词描述
            use_hierarchy: 布尔值，是否在描述中包含编码的层次结构信息

        Returns:
            包含两个元素的元组：
            - synthetic_sample: 生成的指导性文本字符串
            - preprocessed_result: 预处理后的文本特征元组，包含：
                - input_ids: 分词后的输入ID张量，形状为 (num_chunks, chunk_size)
                - attention_mask: 注意力掩码张量，形状为 (num_chunks, chunk_size)
                - num_chunks: 文本分块数量
                - offset_mapping: 字符偏移映射列表，用于跟踪原始文本位置

        Raises:
            KeyError: 如果指定的编码在 self.code2idx、self.code_synonyms 或 self.code_hierarchy 中不存在
        """
        # 根据是否使用同义词和层次结构生成合成样本
        if use_synonyms:
            code_expressions = [
                random.choice(self.code_synonyms[code]) for code in codes
            ]
        else:
            code_ids = [self.code2idx[code] for code in codes]
            code_expressions = [self.code_descriptions[code_id] for code_id in code_ids]
        if use_hierarchy:
            code_hierarchy = [self.code_hierarchy[code] for code in codes]
            code_expressions = [
                hierarchy + ", " + code_expression
                for code_expression, hierarchy in zip(code_expressions, code_hierarchy)
            ]
        if self.use_shuffle:
            random.shuffle(code_expressions)
        synthetic_sample = ". ".join(code_expressions)
        return synthetic_sample, self.preprocess_text(synthetic_sample)


def data_collator(
    samples,
):
    """用于将多个样本整理成一个批次数据的函数。

        该函数接收一个样本字典列表，将其转换为适合模型训练或推理的批次格式，
        主要处理文本特征、注意力掩码、标签等数据的批处理。

        Args:
            samples: 样本字典列表，每个样本字典包含模型所需的各种特征和标签

        Returns:
            batch: 整理后的批次字典，包含以下键值对：
                - raw_text: 原始文本列表
                - raw_label: 原始标签列表
                - raw_guideline: (可选)原始指导性文本列表
                - input_ids: (可选)拼接后的输入ID张量，形状为(num_chunks, chunk_size)
                - attention_mask: (可选)拼接后的注意力掩码张量
                - guidance_input_ids: (可选)指导性文本的输入ID张量
                - guidance_attention_mask: (可选)指导性文本的注意力掩码张量
                - num_chunks: (可选)每个样本的分块数量列表
                - guidance_num_chunks: (可选)每个样本指导性文本的分块数量列表
                - label: (可选)拼接后的标签张量，形状为(batch_size, num_labels)
        """
    batch = dict()

    # batch["idx"] = [sample["idx"] for sample in samples]
    batch["raw_text"] = [sample["raw_text"] for sample in samples]
    batch["raw_label"] = [sample["raw_label"] for sample in samples]
    # 添加性别特征到批次数据
    batch["gender"] = [sample["gender"] for sample in samples]
    # 添加年龄特征到批次数据
    batch["age"] = [sample.get("age", None) for sample in samples]
    # 添加年龄分层特征到批次数据
    batch["age_category"] = [sample.get("age_category", None) for sample in samples]
    if "raw_guideline" in samples[0]:
        batch["raw_guideline"] = [sample["raw_guideline"] for sample in samples]

    for key in [
        "input_ids",
        "attention_mask",
        "guidance_input_ids",
        "guidance_attention_mask",
    ]:
        if key in samples[0]:
            batch[key] = torch.cat(
                [sample[key] for sample in samples]
            )  # (num_chunks, chunk_size)

    for key in ["num_chunks", "guidance_num_chunks"]:
        if key in samples[0]:
            batch[key] = [sample[key] for sample in samples]

    # one-hot labels
    for key in ["label"]:
        if key in samples[0]:
            # (batch_size, num_labels)
            batch[key] = torch.cat([sample[key].unsqueeze(0) for sample in samples])

    return batch


if __name__ == "__main__":

    tokenizer = AutoTokenizer.from_pretrained(
        "models/RoBERTa-base-PM-M3-Voc-distill-align-hf",
        use_fast=True,
        do_lower_case=True,
    )
    dev_data_path = "data/mimic4_icd9/train.pkl"
    code_df = pd.read_csv("data/mimic4_icd9/codes.csv", sep="\t")
    code_list = code_df["code"].tolist()
    code_descriptions = code_df["desc"].tolist()
    code2idx = {code: idx for idx, code in enumerate(code_list)}
    dev_dataset = EHRDataset(dev_data_path, tokenizer, 3072, 128, code2idx)

    batch_size = 2
    dev_dataloader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        collate_fn=data_collator,
    )
    for batch in tqdm(dev_dataloader):
        pass
