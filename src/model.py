from typing import Optional
from dataclasses import dataclass

import ipdb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import BCEWithLogitsLoss
from transformers import AutoModel, PreTrainedModel, RobertaModel
from transformers.modeling_outputs import ModelOutput


@dataclass
class Output(ModelOutput):
    logits: torch.FloatTensor = None
    bce_loss: Optional[torch.FloatTensor] = None
    sim_loss: Optional[torch.FloatTensor] = None
    rdrop_loss: Optional[torch.FloatTensor] = None
    attention_weights: Optional[torch.FloatTensor] = None
    positive_loss: Optional[torch.FloatTensor] = None
    retrieve_loss: Optional[torch.FloatTensor] = None


class IcdCodeModel(PreTrainedModel):
    def __init__(self, config, load_plm_weights=False):
        # 调用父类PreTrainedModel的初始化方法，传入配置对象
        super().__init__(config)
        # 预训练模型路径配置
        self.model_name_or_path = config.model_name_or_path
        # 超参数设置
        # 标签数量，对应ICD编码的种类数
        self.num_labels = config.num_labels
        # 嵌入数量
        self.num_embeddings = config.num_embeddings
        # 隐藏层维度大小
        self.hidden_size = config.hidden_size
        # 注意力机制类型配置
        # label attention / cross attention
        # 是否使用交叉注意力机制
        self.use_cross_attention = config.use_cross_attention
        # 二分类交叉熵损失函数（带sigmoid）
        self.bce_loss_fn = BCEWithLogitsLoss()
        # Synthetic Guidance
        # 合成引导配置
        # 是否使用引导数据
        self.use_guidance = config.use_guidance
        # 是否使用相似度损失
        self.use_sim_loss = config.use_sim_loss
        # 相似度损失的权重系数
        self.lambda_sim_loss = config.lambda_sim_loss
        self.use_positive_loss = config.use_positive_loss
        self.positive_loss_alpha = config.positive_loss_alpha
        
        # Retrieve Loss
        # 检索特征损失配置
        # 是否使用检索特征与代码嵌入之间的损失
        self.use_retrieve_loss = config.use_retrieve_loss
        # 检索特征损失的权重系数
        self.lambda_retrieve_loss = config.lambda_retrieve_loss

        # Gender Feature
        # 性别特征配置
        # 是否使用性别特征
        self.use_gender = config.use_gender
        
        # Age Feature
        # 年龄特征配置
        # 是否使用年龄特征
        self.use_age = config.use_age
        # 年龄特征类型：continuous（连续值）或categorical（分层类别）
        self.age_feature_type = getattr(config, 'age_feature_type', 'categorical')

        # Tricks
        # Biaffine
        # 模型优化技巧配置
        # 双线性变换
        self.use_biaffine = config.use_biaffine
        # R-Drop正则化
        # 是否使用R-Drop正则化
        self.use_rdrop = config.use_rdrop
        # R-Drop正则化的权重系数
        self.rdrop_alpha = config.rdrop_alpha

        # 根据参数决定如何初始化文本编码器
        if load_plm_weights:
            # 从预训练模型加载权重
            self.text_encoder = AutoModel.from_pretrained(
                # 预训练模型路径
                self.model_name_or_path,
                # 模型配置
                config=config,
            )
        else:
            # 使用随机初始化的RoBERTa模型
            self.text_encoder = RobertaModel(config=config)

        # 初始化检索嵌入层（可学习的参数）
        self.retrieve_embedding = nn.Parameter(
            torch.normal(
                # 均值为0
                mean=0.0,
                # 标准差为配置中的初始化范围
                std=self.config.initializer_range,
                # 形状为[嵌入数量, 隐藏层维度]
                size=(self.num_embeddings, self.hidden_size),
            )
        )
        # 初始化分类嵌入层（可学习的参数）
        self.classify_embedding = nn.Parameter(
            torch.normal(
                # 均值为0
                mean=0.0,
                # 标准差为配置中的初始化范围
                std=self.config.initializer_range,
                # 形状为[标签数量, 隐藏层维度]
                size=(self.num_labels, self.hidden_size),
            )
        )

        # 根据配置选择注意力机制类型
        if self.use_cross_attention:
            # 使用交叉注意力机制
            self.cross_attention = CrossAttention(self.hidden_size)
        else:
            # 使用标签注意力机制
            self.cross_attention = LabelAttention(self.hidden_size)

        # 初始化分类器
        self.classifier = LinearClassifier(
            # 标签数量
            self.num_labels, 
            # 隐藏层维度
            self.hidden_size, 
            # 是否使用双线性变换
            use_biaffine=self.use_biaffine
        )
        # 添加性别特征处理层
        # 性别编码器：将性别字符串编码为数值特征
        self.gender_encoder = nn.Embedding(3, self.hidden_size)  # 3种性别：F, M, Unknown
        # 性别特征融合层：将性别特征与文本特征融合
        self.gender_fusion = nn.Linear(self.hidden_size * 2, self.hidden_size)
        
        # 添加年龄特征处理层
        if self.use_age:
            if self.age_feature_type == 'continuous':
                # 连续年龄编码器：将年龄数值编码为特征向量
                self.age_encoder = nn.Linear(1, self.hidden_size)
            else:
                # 分层年龄编码器：将年龄类别编码为特征向量
                # 6个年龄类别：child, young_adult, middle_age, elderly, very_elderly, Unknown
                self.age_encoder = nn.Embedding(6, self.hidden_size)
            # 年龄特征融合层：将年龄特征与文本特征融合
            self.age_fusion = nn.Linear(self.hidden_size * 2, self.hidden_size)
        
        # 添加同时融合性别和年龄特征的融合层
        self.gender_age_fusion = nn.Linear(self.hidden_size * 3, self.hidden_size)
        
        # 初始化模型权重
        self.init_weights()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        num_chunks=None,
        label=None,
        guidance_input_ids=None,
        guidance_attention_mask=None,
        guidance_num_chunks=None,
        gender=None,
        age=None,
        age_category=None,
        **kwargs,
    ):
        """
        input_ids: (num_chunks, chunk_size)
        attention_mask: (num_chunks, chunk_size)
        num_chunks: list[int]
        return: (bs, num_chunks * chunk_size, hidden_size)
        """

        # 训练模式下，如果启用了指导功能，将原始输入和指导输入拼接
        if self.training and self.use_guidance:
            # 拼接输入ID
            input_ids = torch.cat([input_ids, guidance_input_ids], dim=0)
            # 拼接注意力掩码
            attention_mask = torch.cat([attention_mask, guidance_attention_mask], dim=0)
            # 合并分块数量列表
            num_chunks += guidance_num_chunks
            # 标签也重复一份用于指导数据
            label = torch.cat([label, label], dim=0)

        # 训练模式下，如果启用了R-Drop正则化，将输入重复一份
        if self.training and self.use_rdrop:
            # 使用R-Drop正则化技术
            # 输入ID重复
            input_ids = torch.cat([input_ids, input_ids], dim=0)
            # 注意力掩码重复
            attention_mask = torch.cat([attention_mask, attention_mask], dim=0)
            # 分块数量列表重复
            num_chunks += num_chunks
            # 标签重复
            label = torch.cat([label, label], dim=0)

        # 获取输入形状和设备信息
        # 提取每个分块的大小
        _, chunk_size = input_ids.size()
        # 获取设备信息
        device = input_ids.device
        # 计算批次中最大文本长度
        max_token_length = max(num_chunks) * chunk_size
        # 将输入传入文本编码器，获取特征表示，提取最后一层的隐藏状态
        text_features = self.text_encoder(input_ids, attention_mask=attention_mask)[0]

        # 处理每个样本的文本特征
        # 分块索引初始化
        chunk_idx = 0
        # 用于存储处理后的特征和掩码
        text_feature_list, attention_mask_list = [], []

        # 遍历每个样本的分块数量
        for num_chunk in num_chunks:
            # 处理当前样本的文本特征
            text_feature_list.append(
                torch.cat(
                    [
                        # 提取当前样本的所有分块特征并展平
                        text_features[chunk_idx : chunk_idx + num_chunk].view(
                            num_chunk * chunk_size, self.hidden_size
                        ),
                        # 填充0以对齐到最大长度
                        torch.zeros(
                            max_token_length - num_chunk * chunk_size, self.hidden_size
                        ).to(device),
                    ]
                )
            )
            # 处理当前样本的注意力掩码
            attention_mask_list.append(
                torch.cat(
                    [
                        # 提取当前样本的所有分块掩码并展平
                        attention_mask[chunk_idx : chunk_idx + num_chunk].view(
                            num_chunk * chunk_size
                        ),
                        # 填充0以对齐到最大长度
                        torch.zeros(max_token_length - num_chunk * chunk_size).to(
                            device
                        ),
                    ]
                )
            )
            # 更新分块索引
            chunk_idx += num_chunk

        # 将处理后的特征和掩码堆叠成批次
        # 形状: (batch_size, max_token_length, hidden_size)
        text_features = torch.stack(text_feature_list, dim=0)
        # 形状: (batch_size, max_token_length)
        attention_mask = torch.stack(attention_mask_list, dim=0)

        # 处理性别特征和年龄特征
        if (gender is not None and self.use_gender) or (age is not None and self.use_age):
            # 初始化特征列表
            features_to_fuse = [text_features]
            
            # 处理性别特征（如果提供且启用性别特征）
            if gender is not None and self.use_gender:
                # 将性别字符串转换为索引：F->0, M->1, Unknown->2
                gender_mapping = {'F': 0, 'M': 1, 'Unknown': 2}
                gender_indices = torch.tensor([gender_mapping.get(g, 2) for g in gender], device=input_ids.device)
                
                # 获取性别嵌入特征
                gender_features = self.gender_encoder(gender_indices)  # (batch_size, hidden_size)

                # 训练模式下，如果启用了指导功能，将性别特征也拼接
                if self.training and self.use_guidance:
                    gender_features = torch.cat([gender_features, gender_features], dim=0)

                # 训练模式下，如果启用了R-Drop正则化，将性别特征也重复
                if self.training and self.use_rdrop:
                    gender_features = torch.cat([gender_features, gender_features], dim=0)

                # 将性别特征扩展到与文本特征相同的维度
                gender_features_expanded = gender_features.unsqueeze(1).expand(-1, text_features.size(1), -1)  # (batch_size, max_token_length, hidden_size)
                features_to_fuse.append(gender_features_expanded)
            
            # 处理年龄特征（如果提供且启用年龄特征）
            if age is not None and self.use_age:
                if self.age_feature_type == 'continuous':
                    # 连续年龄处理
                    # 将年龄转换为张量并处理缺失值
                    age_tensor = torch.tensor([a if a is not None else 0.0 for a in age], 
                                             dtype=torch.float32, device=input_ids.device)
                    # 归一化年龄特征（0-150岁范围）
                    age_normalized = age_tensor / 150.0  # 归一化到[0, 1]范围
                    
                    # 获取年龄特征
                    age_features = self.age_encoder(age_normalized.unsqueeze(-1))  # (batch_size, hidden_size)
                else:
                    # 分层年龄处理
                    # 年龄类别映射：child->0, young_adult->1, middle_age->2, elderly->3, very_elderly->4, Unknown->5
                    age_category_mapping = {
                        'child': 0, 'young_adult': 1, 'middle_age': 2, 
                        'elderly': 3, 'very_elderly': 4, 'Unknown': 5
                    }
                    # 将年龄类别转换为索引，缺失值映射为5（Unknown类别）
                    age_indices = torch.tensor([age_category_mapping.get(a, 5) if a is not None else 5 for a in age_category], 
                                              dtype=torch.long, device=input_ids.device)
                    
                    # 获取年龄类别嵌入特征
                    age_features = self.age_encoder(age_indices)  # (batch_size, hidden_size)
                
                # 训练模式下，如果启用了指导功能，将年龄特征也拼接
                if self.training and self.use_guidance:
                    age_features = torch.cat([age_features, age_features], dim=0)
                
                # 训练模式下，如果启用了R-Drop正则化，将年龄特征也重复
                if self.training and self.use_rdrop:
                    age_features = torch.cat([age_features, age_features], dim=0)
                
                # 将年龄特征扩展到与文本特征相同的维度
                age_features_expanded = age_features.unsqueeze(1).expand(-1, text_features.size(1), -1)  # (batch_size, max_token_length, hidden_size)
                features_to_fuse.append(age_features_expanded)
            
            # 根据特征数量选择融合方式
            if len(features_to_fuse) == 2:  # 只有性别或只有年龄
                # 单个特征融合
                combined_features = torch.cat(features_to_fuse, dim=-1)
                if gender is not None and self.use_gender:
                    text_features = self.gender_fusion(combined_features)
                else:
                    text_features = self.age_fusion(combined_features)
            elif len(features_to_fuse) == 3:  # 同时有性别和年龄
                # 同时融合性别和年龄特征
                combined_features = torch.cat(features_to_fuse, dim=-1)  # (batch_size, max_token_length, hidden_size * 3)
                text_features = self.gender_age_fusion(combined_features)  # (batch_size, max_token_length, hidden_size)

        # 获取检索嵌入
        # 形状: (num_embeddings, hidden_size)
        retrieve_embedding = self.retrieve_embedding

        # (bs, num_codes, length), (bs, num_labels, hidden_size)
        # 通过交叉注意力机制获取注意力权重和检索特征
        # 返回值: (batch_size, num_codes, length) 和 (batch_size, num_labels, hidden_size)
        att_weights, retrieved_features = self.cross_attention(
            retrieve_embedding, text_features, attention_mask
        )

        # 根据是否使用双线性变换选择不同的分类路径
        if self.use_biaffine:
            # 使用双线性分类器
            logits = self.classifier(retrieve_embedding, retrieved_features)
        else:
            # 使用标准分类器
            logits = self.classifier(self.classify_embedding, retrieved_features)
        # logits.retain_grad()

        # 如果提供了标签，则计算损失
        if label is not None:
            # 计算二元交叉熵损失
            bce_loss = self.bce_loss_fn(logits, label)
            
            # 计算正标签损失
            positive_loss = torch.tensor(0.0, device=logits.device)
            if self.use_positive_loss:
                # 创建正标签掩码，只计算正标签的损失
                positive_mask = label.bool()
                if positive_mask.any():
                    # 只对正标签计算二元交叉熵损失
                    positive_loss = self.bce_loss_fn(
                        logits[positive_mask], 
                        label[positive_mask]
                    )
            # 计算R-Drop损失（如果启用）
            if self.training and self.use_rdrop:
                if self.use_guidance:
                    # 同时使用指导和R-Drop时，将logits分为4份
                    logits_a, _, logits_b, __ = logits.chunk(4)
                else:
                    # (bs * 2, num_labels)
                    # 仅使用R-Drop时，将logits分为2份
                    logits_a, logits_b = logits.chunk(2)
                    # rdrop_loss = self.kl_loss(logits_a, logits_b)
                # 计算KL散度损失作为R-Drop正则化
                rdrop_loss = self.kl_loss(logits_a, logits_b, self.num_labels)
            else:
                # 未启用R-Drop时损失为0
                rdrop_loss = 0
            
            # 计算相似度损失（如果同时启用指导和相似度损失）
            if self.training and self.use_guidance and self.use_sim_loss:
                # (2 * num_positive_labels, hidden_size)
                # 提取正样本的证据特征
                # 形状: (2 * num_positive_labels, hidden_size)
                evidence = retrieved_features[label.bool()]
                # (num_positive_labels, hidden_size)
                if self.use_rdrop:
                    # 同时使用R-Drop时，将证据分为4份
                    (
                        sample_evidence1,
                        guidance_evidence1,
                        sample_evidence2,
                        guidance_evidence2,
                    ) = evidence.chunk(4)

                    # 计算两组样本和指导证据之间的余弦相似度损失
                    sim_loss = (
                        1
                        - F.cosine_similarity(
                            sample_evidence1, guidance_evidence1
                        ).mean()
                        + 1
                        - F.cosine_similarity(
                            sample_evidence2, guidance_evidence2
                        ).mean()
                    ) / 2
                else:
                    # 仅使用指导时，将证据分为2份
                    sample_evidence, guideline_evidence = evidence.chunk(2)
                    # 计算样本和指导证据之间的余 cosine_similarity度损失
                    sim_loss = (
                        1
                        - F.cosine_similarity(
                            sample_evidence, guideline_evidence
                        ).mean()
                    )
            else:
                # 未启用相似度损失时损失为0
                sim_loss = 0
            
            # 计算检索特征损失（如果启用检索特征损失）
            if self.training and self.use_retrieve_loss:
                # 获取正样本的索引
                positive_mask = label.bool()
                if positive_mask.any():
                    # 提取正样本对应的检索特征
                    positive_retrieved_features = retrieved_features[positive_mask]
                    
                    # 获取对应的代码嵌入特征
                    # 首先找到正样本对应的代码索引
                    batch_size, num_labels = label.shape
                    code_indices = torch.arange(num_labels, device=label.device).unsqueeze(0).expand(batch_size, num_labels)
                    positive_code_indices = code_indices[positive_mask]
                    
                    # 从retrieve_embedding中提取对应的代码特征
                    positive_code_features = self.retrieve_embedding[positive_code_indices]
                    
                    # 计算检索特征与代码嵌入特征之间的余弦相似度损失
                    retrieve_loss = (
                        1 - F.cosine_similarity(positive_retrieved_features, positive_code_features).mean()
                    )
                else:
                    # 如果没有正样本，损失为0
                    retrieve_loss = torch.tensor(0.0, device=logits.device)
            else:
                # 未启用检索特征损失时损失为0
                retrieve_loss = torch.tensor(0.0, device=logits.device)

        else:
            # 未提供标签时，损失均为None
            bce_loss = None
            sim_loss = None
            rdrop_loss = None
            positive_loss = None
            retrieve_loss = None
        
        # 返回模型输出结果
        return Output(
            # 模型预测的logits
            logits=logits,
            # 二元交叉熵损失
            bce_loss=bce_loss,
            # 相似度损失
            sim_loss=sim_loss,
            # R-Drop正则化损失
            rdrop_loss=rdrop_loss,
            # 注意力权重
            attention_weights=att_weights,
            # 正标签损失
            positive_loss=positive_loss,
            # 检索特征损失
            retrieve_loss=retrieve_loss,
        )

    def kl_loss(self, p, q, label_avg_num):
        p = p.contiguous()
        q = q.contiguous()

        p_loss = F.kl_div(
            F.log_softmax(p, dim=-1), F.softmax(q, dim=-1), reduction="none"
        )
        q_loss = F.kl_div(
            F.log_softmax(q, dim=-1), F.softmax(p, dim=-1), reduction="none"
        )

        # p_loss = F.kl_div(F.logsigmoid(p), F.sigmoid(q), reduction="none")
        # q_loss = F.kl_div(F.logsigmoid(q), F.sigmoid(p), reduction="none")

        if label_avg_num is not None:
            p_loss = (p_loss.sum(dim=1) / label_avg_num).mean()
            q_loss = (q_loss.sum(dim=1) / label_avg_num).mean()
        else:
            p_loss = p_loss.mean()
            q_loss = q_loss.mean()

        loss = (p_loss + q_loss) / 2

        return loss

    @torch.no_grad()
    def retrieve_embed_init(self, idx, input_ids, attention_mask):
        """初始化检索嵌入向量
        
        该方法使用预训练模型处理代码描述文本，获取语义特征，并将其作为初始嵌入
        向量存储到retrieve_embedding参数中。使用torch.no_grad()装饰器确保不进行梯度计算。
        
        参数:
            idx: 要初始化的嵌入向量索引
            input_ids: 代码描述文本的token ID序列，形状为[batch_size, sequence_length]
            attention_mask: 注意力掩码，标记有效token的位置，形状为[batch_size, sequence_length]
        """
        # 获取预训练模型所在的设备，确保输入数据在同一设备上
        device = self.text_encoder.device
        # 将代码描述文本输入到预训练模型中，获取最后一层的隐藏状态
        code_desc_features = self.text_encoder(
            input_ids.to(device), attention_mask=attention_mask.to(device)
        )[0]  # [batch_size, sequence_length, hidden_size]
        
        # 使用最大池化(max pooling)聚合序列特征，获取每个代码描述的最终表示
        # 注释掉的是平均池化(mean pooling)的实现方式
        # code_desc_features = code_desc_features.mean(dim=1)  # 平均池化
        code_desc_features = code_desc_features.max(dim=1)[0]  # 最大池化，[batch_size, hidden_size]
        
        # 将获取的特征向量赋值给指定索引位置的检索嵌入参数
        self.retrieve_embedding[idx] = code_desc_features

    @torch.no_grad()
    def classifier_embed_init(self):
        """初始化分类嵌入向量
        
        该方法将已初始化的检索嵌入向量的前num_labels个复制到分类嵌入向量中，
        使得分类嵌入和检索嵌入在初始阶段共享相同的语义表示。使用torch.no_grad()
        装饰器确保不进行梯度计算。
        
        实现细节：
        - 使用切片操作获取检索嵌入的前num_labels个向量
        - 使用原地赋值操作(:=)将这些向量复制到分类嵌入中
        - 这确保了两种嵌入在初始化阶段保持语义一致性
        """
        # 将检索嵌入矩阵的前num_labels个向量赋值给分类嵌入矩阵
        # 确保分类嵌入和检索嵌入在初始化时共享相同的语义表示
        self.classify_embedding[:] = self.retrieve_embedding[: self.num_labels]

    @torch.no_grad()
    def get_topk_pred(self, pred, k=8):
        topk_pred, topk_idx = torch.topk(pred, k, dim=1)
        topk_pred = torch.sigmoid(topk_pred)
        return topk_pred, topk_idx

    @torch.no_grad()
    def get_max_att_weight_and_pos(self, attention_weights):
        # (bs, num_labels, length) -> (bs, num_labels)
        max_values, max_indices = attention_weights.max(dim=2)
        return max_values, max_indices

    def _init_weights(self, module):
        """Initialize the weights"""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()


class CrossAttention(nn.Module):
    """
    交叉注意力机制模块，用于捕获代码特征和文本特征之间的交互关系。
    
    该模块实现了一种变体的注意力机制，其中代码特征作为查询，文本特征通过线性变换分别作为键和值。
    这允许模型关注文本中与特定代码最相关的部分，从而更好地捕获它们之间的语义关联。
    
    参数:
        hidden_size: 隐藏层维度大小，决定了特征表示的维度
    """
    def __init__(self, hidden_size):
        super().__init__()
        # 注释掉的查询投影层，当前实现直接使用code_features作为查询
        # self.w_q = nn.Linear(hidden_size, hidden_size, bias=False)
        
        # 键投影层，将文本特征投影到键空间
        self.w_k = nn.Linear(hidden_size, hidden_size, bias=False)
        
        # 值投影层，将文本特征投影到值空间
        self.w_v = nn.Linear(hidden_size, hidden_size)
        
        # 层归一化，用于稳定训练过程
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, code_features, text_features, attention_mask):
        """
        前向传播函数，计算代码特征和文本特征之间的注意力权重，并生成加权特征表示。
        
        参数:
            code_features: 代码特征张量，形状为[num_codes, hidden_size]
            text_features: 文本特征张量，形状为[batch_size, sequence_length, hidden_size]
            attention_mask: 注意力掩码，标记有效文本位置，形状为[batch_size, sequence_length]
            
        返回:
            att_weights: 注意力权重，形状为[batch_size, num_codes, sequence_length]
            weighted_feature: 加权后的特征表示，形状为[batch_size, num_codes, hidden_size]
        """
        # 获取代码特征的数量
        num_codes = code_features.size(0)
        
        # 计算注意力分数：code_features作为查询，文本特征通过w_k投影作为键
        # 结果形状: [batch_size, num_codes, sequence_length]
        att_weights = code_features @ self.w_k(text_features).transpose(1, 2)
        
        # 对注意力分数应用softmax，使其在序列维度上归一化
        # 形状保持: [batch_size, num_codes, sequence_length]
        att_weights = nn.functional.softmax(att_weights, dim=-1)
        
        # 使用注意力权重对文本特征的值部分进行加权求和
        # 文本特征通过w_v投影作为值
        # 结果形状: [batch_size, num_codes, hidden_size]
        weighted_feature = att_weights @ self.w_v(text_features)
        # 可选实现：不使用值投影，直接使用原始文本特征
        # weighted_feature = att_weights @ text_features
        
        # 应用层归一化稳定特征表示
        weighted_feature = self.layer_norm(weighted_feature)
        
        # 返回注意力权重和加权特征
        return att_weights, weighted_feature


class LabelAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, code_features, text_features, attention_mask):
        """
        text_features: (bs, num_chunks * chunk_size, hidden_size)
        code_features: (num_labels, hidden_size) if not use bios kg
                    or (bs, num_labels, hidden_size) if use bios kg
        """
        # (bs, num_chunks * chunk_size, hidden_size)
        projected = torch.tanh(self.proj(text_features))
        # (bs, num_chunks * chunk_size, num_labels)
        att_weights = projected @ code_features.transpose(-1, -2)

        num_labels = att_weights.size(2)
        # # padding mask
        # att_weights = att_weights.masked_fill(
        #     attention_mask.unsqueeze(-1).repeat(1, 1, num_labels) == 0,
        #     float("-inf"),
        # )
        # (bs, num_labels, num_chunks * chunk_size)
        att_weights = nn.functional.softmax(att_weights, dim=1).transpose(1, 2)
        # (bs, num_labels, hidden_size)
        weighted_output = att_weights @ text_features
        return att_weights, weighted_output


class LinearClassifier(nn.Module):
    """
    线性分类器模块，用于ICD编码预测任务的最终分类阶段。
    
    该模块实现了一种高效的分类机制，通过代码嵌入向量和代码特定特征向量的交互
    来生成分类预测分数。支持标准模式和双线性变换模式，后者增加了模型的表达能力。
    
    参数:
        num_labels: ICD编码的总数量，即分类任务的类别数
        hidden_size: 隐藏层维度大小，决定了特征表示的维度
        use_biaffine: 是否使用双线性变换来增强特征交互，默认为False
    """
    def __init__(self, num_labels, hidden_size, use_biaffine=False):
        super().__init__()
        # 保存是否使用双线性变换的标志
        self.use_biaffine = use_biaffine
        # 当启用双线性变换时，初始化一个线性投影层
        if use_biaffine:
            # 线性层用于对代码嵌入进行变换，增强特征表示能力
            self.linear = nn.Linear(hidden_size, hidden_size, bias=False)
        # 每个ICD编码的偏置参数，可学习的参数
        self.bias = nn.Parameter(torch.zeros(num_labels))

    def forward(self, code_embedding, code_specific_features):
        """
        前向传播函数，计算ICD编码的预测分数。
        
        参数:
            code_embedding: 代码嵌入向量，形状为[num_labels, hidden_size]，
                           表示每个ICD编码的预定义嵌入表示
            code_specific_features: 代码特定特征，形状为[batch_size, num_labels, hidden_size]，
                                  表示通过注意力机制从文本中提取的与每个ICD编码相关的特征
        
        返回:
            logits: 预测分数，形状为[batch_size, num_labels]，表示每个样本在每个ICD编码上的预测值
        """
        # 如果启用了双线性变换，先对代码嵌入进行线性变换
        if self.use_biaffine:
            # 线性变换: [num_labels, hidden_size] -> [num_labels, hidden_size]
            code_embedding = self.linear(code_embedding)
        
        # 计算预测分数的三个步骤:
        # 1. 元素级乘法: [num_labels, hidden_size] * [batch_size, num_labels, hidden_size] -> [batch_size, num_labels, hidden_size]
        # 2. 沿特征维度求和: [batch_size, num_labels, hidden_size] -> [batch_size, num_labels]
        # 3. 添加偏置项: [batch_size, num_labels] + [num_labels] -> [batch_size, num_labels]
        logits = code_embedding.mul(code_specific_features).sum(dim=2).add(self.bias)
        
        # 返回预测分数，后续会通过sigmoid激活函数转换为概率
        return logits


if __name__ == "__main__":
    pass