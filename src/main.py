import logging
import math
import os
import random
import pickle
import json
from functools import partial

import ipdb
from tqdm.auto import tqdm
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data.dataloader import DataLoader, default_collate
from accelerate import Accelerator, DistributedDataParallelKwargs
from swanlab.integration.accelerate import SwanLabTracker
import transformers
import datasets
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModel,
    get_scheduler,
    set_seed,
)

from dataset import EHRDataset, data_collator, DescriptionDataset
from model import IcdCodeModel, Output
from utils import parse_args
from evaluation import (
    metric_with_threshold,
    metric_without_threshold,
    multilabel_ranking_average_precision,
    get_code_group_mask,
    metric_by_group,
)


def limit_threads(cpu_num):
    cpu_num = 4
    os.environ["OMP_NUM_THREADS"] = str(cpu_num)
    os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_num)
    os.environ["MKL_NUM_THREADS"] = str(cpu_num)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(cpu_num)
    os.environ["NUMEXPR_NUM_THREADS"] = str(cpu_num)
    torch.set_num_threads(cpu_num)


logger = logging.getLogger(__name__)


def get_best_threshold(all_preds, all_labels):
    all_preds = all_preds.flatten()
    all_labels = all_labels.flatten()
    sort_arg = torch.argsort(all_preds)
    sort_label = torch.take(all_labels, sort_arg)
    label_count = torch.sum(sort_label)
    correct = label_count - torch.cumsum(sort_label, dim=0)
    predict = all_labels.shape[0] + 1 - torch.cumsum(torch.ones_like(sort_label), dim=0)
    f1 = 2 * correct / (predict + label_count)
    sort_yhat_raw = torch.take(all_preds, sort_arg)
    f1_argmax = torch.argmax(f1)
    best_threshold = sort_yhat_raw[f1_argmax]
    return best_threshold.item()


def write_metrics(sub, metrics, output_dir, filename):
    metric_names, metric_values = metrics.keys(), metrics.values()
    metric_names = [""] + [k for k in metric_names]
    
    # 格式化指标值，对学习率使用科学计数法，其他指标使用常规格式化
    formatted_values = []
    for name, value in zip(metric_names[1:], metric_values):
        if "learning_rate" in name or "lr" in name:
            # 对学习率使用科学计数法，避免小数值被四舍五入为0
            formatted_values.append("{:.2e}".format(value))
        else:
            formatted_values.append("{:.4f}".format(value))
    
    metric_values = [sub] + formatted_values
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    if not os.path.exists(f"{output_dir}/{filename}"):
        with open(f"{output_dir}/{filename}", "w") as f:
            f.write(",".join(metric_names) + "\n")
            f.write(",".join(metric_values) + "\n")
    else:
        with open(f"{output_dir}/{filename}", "a") as f:
            f.write(",".join(metric_values) + "\n")


def save_pred_results(
    all_preds,
    all_labels,
    test_dataset,
    code2idx,
    idx2code,
    code_descriptions,
    output_dir,
    save_topk_results=False,
    all_topk_logits=None,
    all_topk_ids=None,
    all_att_value=None,
    all_att_pos=None,
):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    if save_topk_results:
        all_topk_logits = all_topk_logits.tolist()
        all_topk_ids = all_topk_ids.tolist()
        all_att_value = all_att_value.tolist()
        all_att_pos = all_att_pos.tolist()

    for i in range(len(all_preds)):
        sample = test_dataset[i]
        raw_text = sample["raw_text"]
        pred_logits = all_preds[i]
        pred_idx = (pred_logits > 0.5).nonzero(as_tuple=True)[0].tolist()
        logits_ = pred_logits[pred_idx]
        pred_codes = [idx2code[idx] for idx in pred_idx]
        label_codes = sample["raw_label"]
        label_idx = [code2idx[code] for code in label_codes]
        label_pred = [round(pred_logits[_].item(), 4) for _ in label_idx]
        recall = (
            len(set(label_codes) & set(pred_codes)) / len(label_codes)
            if len(label_codes) > 0
            else 0
        )
        precision = (
            len(set(label_codes) & set(pred_codes)) / len(pred_codes)
            if len(pred_codes) > 0
            else 0
        )
        f1 = (
            round(2 * recall * precision / (recall + precision), 4)
            if recall + precision > 0
            else 0
        )

        if save_topk_results:
            topk_idx, topk_logits, att_pos, att_value = (
                all_topk_ids[i],
                all_topk_logits[i],
                all_att_pos[i],
                all_att_value[i],
            )
            topk_codes = [idx2code[idx] for idx in topk_idx]
            offset_mapping = sample["offset_mapping"]
            label_att_pos = [att_pos[idx] for idx in label_idx]
            label_att_value = [round(att_value[idx], 4) for idx in label_idx]
            topk_att_pos = [att_pos[idx] for idx in topk_idx]
            topk_att_value = [round(att_value[idx], 4) for idx in topk_idx]
            topk_pred = [round(v, 4) for v in topk_logits]

        with open(os.path.join(output_dir, f"{i}_{f1}.txt"), "w") as f:
            f.write(f"Text: {raw_text}\n")
            f.write(f"Labels:\n")
            for code, pred in zip(label_codes, label_pred):
                f.write(f"{code} {code_descriptions[code2idx[code]]} {pred}\n")
            f.write(f"Pred Codes:\n")
            for code, pred in zip(pred_codes, logits_):
                f.write(f"{code} {code_descriptions[code2idx[code]]}\n")
            f.write(f"F1: {f1}\n")
            f.write(f"Precision: {precision}\n")
            f.write(f"Recall: {recall}\n")

            if save_topk_results:
                f.write(f"Topk:\n")
                for code, pos, value, pred in zip(
                    topk_codes, topk_att_pos, topk_att_value, topk_pred
                ):
                    if 0 < pos < len(offset_mapping) - 1:
                        s, e = offset_mapping[pos]
                        corresponding_text = raw_text[s:e]
                    else:
                        corresponding_text = "padding"
                    f.write(
                        f"{code} {code_descriptions[code2idx[code]]}\n  Att: {corresponding_text} {value} Pred: {pred}\n"
                    )


def main():
    """
    GKI-ICD框架的主入口函数。

    此函数负责协调整个ICD编码模型的训练和评估过程，包括参数解析、环境设置、模型初始化、数据加载
    以及训练和评估循环的执行。

    主要流程包括：
    1. 参数解析与验证
    2. 线程限制和随机种子设置
    3. 日志系统配置
    4. 预训练模型和分词器加载
    5. 医学编码知识数据加载（描述、同义词、层次结构等）
    6. 数据集和数据加载器准备
    7. 模型初始化与知识注入
    8. 训练循环（若指定训练轮次）
    9. 验证和测试评估
    10. 结果保存与可视化

    Args:
        无（参数通过命令行解析）

    Returns:
        无

    Raises:
        ValueError: 当提供无效参数时
        FileNotFoundError: 当所需数据文件或模型 checkpoint 不存在时
        RuntimeError: 当模型初始化或训练过程中出现问题时
    """
    # 解析命令行参数
    args = parse_args()

    # 限制线程数量，优化多线程性能
    limit_threads(args.num_cores)

     # 如果指定了输出目录，则创建该目录（如果不存在）
    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    # 设置随机种子，确保实验可重复性
    if args.seed is not None:
        set_seed(args.seed)

    # 配置分布式数据并行的参数
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)

    # 初始化SwanLab跟踪器（如果启用）
    if args.use_swanlab:
        tracker = SwanLabTracker(
            project=args.dataset,
            experiment_name=args.name,
        )
        # 初始化加速器，用于分布式训练和日志记录
        accelerator = Accelerator(
            log_with=tracker,
            kwargs_handlers=[ddp_kwargs],
        )
        # 初始化跟踪器配置
        accelerator.init_trackers(
            project_name=args.dataset,
            config={
                "batch_size": args.per_device_train_batch_size
                * args.gradient_accumulation_steps,
                "max_length": args.max_length,
                "chunk_size": args.chunk_size,
                "use_cross_attention": args.use_cross_attention,
                "embed_code_query": args.embed_code_query,
                "use_guidance": args.use_guidance,
                "use_shuffle": args.use_shuffle,
                "use_synonyms": args.use_synonyms,
                "use_hierarchy": args.use_hierarchy,
                "use_sim_loss": args.use_sim_loss,
                "lambda_sim_loss": args.lambda_sim_loss,
                "use_rdrop": args.use_rdrop,
                "rdrop_alpha": args.rdrop_alpha,
                "use_biaffine": args.use_biaffine,
                "use_positive_loss": args.use_positive_loss,
                "positive_loss_alpha": args.positive_loss_alpha,
                "use_retrieve_loss": args.use_retrieve_loss,
                "lambda_retrieve_loss": args.lambda_retrieve_loss,
            },
        )

    else:
        # 不使用SwanLab时的加速器初始化
        accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
    # Make one log on every process with the configuration for debugging.
    # 配置日志系统格式
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    # 记录加速器状态信息
    logger.info(accelerator.state)

    # Setup logging, we only want one process per machine to log things on the screen.
    # accelerator.is_local_main_process is only True for one process per machine.
    # 设置日志级别，只让主进程输出INFO级别的日志
    logger.setLevel(
        logging.INFO if accelerator.is_local_main_process else logging.ERROR
    )
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    # Load pretrained model and tokenizer
    # 加载预训练模型配置
    config = AutoConfig.from_pretrained(args.model_name_or_path)

    # 加载预训练模型的分词器
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        use_fast=not args.use_slow_tokenizer,
        do_lower_case=not args.cased,
    )

    # Code Description & Synonyms
    # 配置代码描述文件路径并加载代码描述数据
    config.code_description_file = args.code_description_file
    code_df = pd.read_csv(args.code_description_file, sep="\t")

    # 加载代码同义词（如果启用）
    if args.use_synonyms:
        config.code_synonyms_file = args.code_synonyms_file
        with open(args.code_synonyms_file, "r") as f:
            code_synonyms = json.load(f)
    else:
        code_synonyms = None

    # 提取代码列表和代码描述列表
    code_list = code_df["code"].tolist()
    code_descriptions = code_df["desc"].tolist()
    # 提取代码列表和代码描述列表
    code2idx = {code: idx for idx, code in enumerate(code_list)}
    idx2code = {idx: code for idx, code in enumerate(code_list)}

    # Code & Frequency
    # 加载代码分布数据并创建代码到频率的映射
    code_distribution_df = pd.read_csv(args.code_distribution_file, sep=",")
    code2freq = dict(
        zip(
            code_distribution_df["code"].tolist(),
            code_distribution_df["total"].tolist(),
        )
    )
    # 获取代码组掩码，用于长尾分析
    group2mask = get_code_group_mask(code2idx, code2freq)

    # Hierarchical Relationship Guidance
    # 加载代码层次结构（如果启用）
    if args.use_hierarchy:
        code_hierarchy = dict()
        group_df = pd.read_csv(args.code_group_file, sep="\t")
        group2name = {
            group: name for group, name in zip(group_df["group"], group_df["name"])
        }
        relation_df = pd.read_csv(args.code_relation_file, sep="\t")
        extra_code_df = pd.read_csv(args.extra_code_description_file, sep="\t")
        code2desc = {
            code: name
            for code, name in zip(extra_code_df["code"], extra_code_df["desc"])
        }

        # 更新代码描述映射
        code2desc.update(dict(zip(code_list, code_descriptions)))

        # 构建代码层次结构
        for idx, row in relation_df.iterrows():
            code = row["code"]
            code_before = code.split(".")[0]
            # Group information
            # 处理组信息
            if len(code_before) == 2:
                proc = row["proc"]
                template = group2name[proc]
            else:
                diag1, diag2 = row["diag1"], row["diag2"]
                template = group2name[diag1] + ", " + group2name[diag2]
            # Extra Code Information
            # 添加额外代码信息
            if code != code_before:
                template = template + ", " + code2desc[code_before]
            # if len(code) - len(code_before) > 2:
            #     template = template + ", " + code_before_to_name[code[:-1]]
            code_hierarchy[code] = template
    else:
        code_hierarchy = None
        # print(code_hierarchy)
        # exit()
    # print(code_hierarchy)
    # ipdb.set_trace()
    # Code Embedding Initilization Using Code Definition
    # 初始化代码嵌入（如果启用）
    if args.embed_code_query:
        definition_dataset = DescriptionDataset(
            code_descriptions=code_descriptions, tokenizer=tokenizer
        )
        description_dataloader = DataLoader(
            definition_dataset,
            pin_memory=True,
            batch_size=64,
            num_workers=6,
        )

    # Pretrained Model
    # 配置模型参数
    config.model_name_or_path = args.model_name_or_path
    # num_labels
    # 标签数量
    config.num_labels = len(code_list)
    # num of retrieve embeddings
    # 嵌入数量
    config.num_embeddings = len(code_list)
    # Architecture
    # 是否使用交叉注意力
    config.use_cross_attention = args.use_cross_attention
    # Use Synthetic Data As Extra Samples to guide the model
    # 是否使用引导数据
    config.use_guidance = args.use_guidance
    # 是否使用同义词
    config.use_synonyms = args.use_synonyms
    # 是否使用层次结构
    config.use_hierarchy = args.use_hierarchy
    # 是否使用相似度损失
    config.use_sim_loss = args.use_sim_loss
    # 相似度损失权重
    config.lambda_sim_loss = args.lambda_sim_loss

    # Tricks
    # 是否使用双线性变换
    config.use_biaffine = args.use_biaffine
    # 是否使用RDrop正则化
    config.use_rdrop = args.use_rdrop
    # RDrop正则化权重
    config.rdrop_alpha = args.rdrop_alpha
    # 是否使用正标签损失
    config.use_positive_loss = args.use_positive_loss
    # 正标签损失权重
    config.positive_loss_alpha = args.positive_loss_alpha
    # 是否使用检索特征损失
    config.use_retrieve_loss = args.use_retrieve_loss
    # 检索特征损失权重
    config.lambda_retrieve_loss = args.lambda_retrieve_loss
    # 是否使用性别特征
    config.use_gender = args.use_gender
    # 是否使用年龄特征
    config.use_age = args.use_age

    # 创建数据整理函数
    my_collate_fn = partial(data_collator)

    # 准备训练和验证数据集（如果指定了训练轮次）
    if args.num_train_epochs > 0:
        train_dataset = EHRDataset(
            args.train_file,
            tokenizer,
            args.max_length,
            args.chunk_size,
            code2idx,
            use_guidance=args.use_guidance,
            code_descriptions=code_descriptions,
            use_shuffle=args.use_shuffle,
            use_synonyms=args.use_synonyms,
            code_synonyms=code_synonyms,
            use_hierarchy=args.use_hierarchy,
            code_hierarchy=code_hierarchy,
        )
        train_dataloader = DataLoader(
            train_dataset,
            shuffle=True,
            collate_fn=my_collate_fn,
            pin_memory=True,
            batch_size=args.per_device_train_batch_size,
            num_workers=6,
        )

        dev_dataset = EHRDataset(
            args.validation_file,
            tokenizer,
            args.max_length,
            args.chunk_size,
            code2idx,
        )
        dev_dataloader = DataLoader(
            dev_dataset,
            collate_fn=my_collate_fn,
            pin_memory=True,
            batch_size=args.per_device_eval_batch_size,
            num_workers=6,
        )

    # 准备测试数据集
    test_dataset = EHRDataset(
        args.test_file,
        tokenizer,
        args.max_length,
        args.chunk_size,
        code2idx,
    )
    test_dataloader = DataLoader(
        test_dataset,
        collate_fn=my_collate_fn,
        pin_memory=True,
        batch_size=args.per_device_eval_batch_size,
        num_workers=6,
    )

    # 初始化模型（训练模式或推理模式）
    if args.num_train_epochs > 0:
        # 从预训练语言模型（PLM, Pre-trained Language Model）加载权重
        # 在 IcdCodeModel 的构造函数中，当此参数为True时，通过 AutoModel.from_pretrained() 加载预训练模型权重：
        model: IcdCodeModel = IcdCodeModel(config, load_plm_weights=True)
    else:
        # 推理模式初始化，加载训练好的模型权重
        model: IcdCodeModel = IcdCodeModel.from_pretrained(
            args.output_dir,
            config=config,
        )

    # Initialzation w/ ICD Knowledge
    # 使用ICD知识初始化模型嵌入（如果启用）
    if args.num_train_epochs > 0 and args.embed_code_query:
        model.eval()
        model.to(torch.device("cuda:0"))
        for batch in description_dataloader:
            model.retrieve_embed_init(**batch)
        model.classifier_embed_init()

    # Prepare everything with our `accelerator`.
    # 准备加速器
    model, test_dataloader = accelerator.prepare(model, test_dataloader)
    
    # 准备优化器和学习率调度器（如果训练）
    if args.num_train_epochs > 0:
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [
                    p
                    for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)
                ],
                "weight_decay": args.weight_decay,
            },
            {
                "params": [
                    p
                    for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.learning_rate)

        train_dataloader, dev_dataloader, optimizer = accelerator.prepare(
            train_dataloader, dev_dataloader, optimizer
        )

        num_update_steps_per_epoch = math.ceil(
            len(train_dataloader) / args.gradient_accumulation_steps
        )

        lr_scheduler = get_scheduler(
            name=args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=args.num_warmup_steps,
            num_training_steps=num_update_steps_per_epoch * args.num_train_epochs,
        )

    # 训练循环
    if args.num_train_epochs > 0:
        # Train!
        # 计算总批量大小：每个设备的批量大小 × 进程数 × 梯度累积步数
        total_batch_size = (
            # 每个设备上的批量大小
            args.per_device_train_batch_size
            # 进程数量（用于分布式训练）
            * accelerator.num_processes
            # 梯度累积步数
            * args.gradient_accumulation_steps
        )
        # 设置梯度累积步数变量
        gradient_accumulation_steps = args.gradient_accumulation_steps
        # 计算总的训练步数：训练轮数 × 每轮更新步数
        max_train_steps = args.num_train_epochs * num_update_steps_per_epoch

        # 记录训练信息日志
        logger.info("***** Running training *****")
        # 训练样本数量
        logger.info(f"  Num examples = {len(train_dataset)}")
        # 训练轮数
        logger.info(f"  Num Epochs = {args.num_train_epochs}")
        # 每个设备上的瞬时批量大小
        logger.info(
            f"  Instantaneous batch size per device = {args.per_device_train_batch_size}"
        )
        # 考虑并行、分布式和梯度累积后的总训练批量大小
        logger.info(
            f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}"
        )
        # 梯度累积步数
        logger.info(
            f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}"
        )
        # 总的优化步数
        logger.info(f"  Total optimization steps = {max_train_steps}")
        # Only show the progress bar once on each machine.
        # 初始化进度条，只在主进程显示
        progress_bar = tqdm(
            range(max_train_steps), disable=not accelerator.is_local_main_process
        )
        # 记录已完成的步数
        completed_steps = 0

        # Training
        # 训练循环
        # 初始化各种损失和指标变量
        bce_loss, sim_loss, rdrop_loss, positive_loss, retrieve_loss, map, guidance_map = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        
        # 对每个训练轮次进行循环
        for epoch in tqdm(range(args.num_train_epochs)):
            # 设置模型为训练模式
            model.train()
            # 初始化本轮损失
            epoch_loss = 0.0
            epoch_positive_loss = 0.0

            # 遍历训练数据加载器中的每个批次
            for step, batch in enumerate(train_dataloader):

                # 前向传播 ：将批次数据传入模型，获取输出 
                # 根据use_gender和use_age参数决定是否添加性别和年龄特征到模型输入
                if args.use_gender or args.use_age:
                    outputs: Output = model(**batch)
                else:
                    outputs: Output = model(**batch)
                # print(f"batch: {json.dumps(batch, ensure_ascii=False, indent=2, default=str)}")

                # 从输出中提取五种损失值
                bce_loss_, sim_loss_, rdrop_loss_, positive_loss_, retrieve_loss_ = (
                    # 二元交叉熵损失
                    outputs.bce_loss,
                    # 相似度损失
                    outputs.sim_loss,
                    # R-Drop正则化损失
                    outputs.rdrop_loss,
                    # 正标签损失
                    outputs.positive_loss,
                    # 检索特征损失
                    outputs.retrieve_loss,
                )

                # 计算总损失
                if epoch == 0:
                    # 第一轮使用较小的正标签损失权重，渐进式引入
                    warmup_alpha = args.positive_loss_alpha * 0.1  # 第一轮使用10%的权重
                    loss = bce_loss_ + args.lambda_sim_loss * sim_loss_ + warmup_alpha * positive_loss_ + args.lambda_retrieve_loss * retrieve_loss_
                else:
                    # 后续轮次加入R-Drop正则化损失，并逐渐增加正标签损失权重
                    warmup_alpha = args.positive_loss_alpha * min(1.0, (epoch + 1) / 10.0)  # 从10%逐渐增加到100%
                    loss = (
                        bce_loss_
                        + args.lambda_sim_loss * sim_loss_
                        + args.rdrop_alpha * rdrop_loss_
                        + warmup_alpha * positive_loss_
                        + args.lambda_retrieve_loss * retrieve_loss_
                    )

                # 反向传播：计算梯度，注意损失要除以梯度累积步数
                accelerator.backward(loss / gradient_accumulation_steps)
                # print(
                #     outputs.logits.grad.max().item(), outputs.logits.grad.min().item()
                # )
                # 累加损失和指标值
                bce_loss += outputs.bce_loss.item() / gradient_accumulation_steps
                # 累加检索特征损失（如果启用了检索特征损失）
                if args.use_retrieve_loss:
                    retrieve_loss += (
                        outputs.retrieve_loss.item() / gradient_accumulation_steps
                    )
                # 获取批次大小和标签数量
                batch_size, num_labels = batch["label"].size(0), batch["label"].size(1)
                # 计算平均精度均值(MAP)指标
                map += (
                    multilabel_ranking_average_precision(
                        # 预测概率
                        outputs.logits.detach()[:batch_size],
                        # 真实标签
                        batch["label"].detach(),
                        # 标签数量
                        num_labels=num_labels,
                    ).item()
                    # 除以梯度累积步数
                    / gradient_accumulation_steps
                )

                # 计算引导数据的指标（如果启用了引导训练）
                if args.use_guidance:
                    guidance_map += (
                        multilabel_ranking_average_precision(
                            # 引导数据的预测
                            outputs.logits.detach()[batch_size : batch_size * 2],
                            # 引导数据的标签
                            batch["label"].detach(),
                            num_labels=num_labels,
                        ).item()
                        / gradient_accumulation_steps
                    )

                    # 如果启用了相似度损失
                    if args.use_sim_loss:
                        sim_loss += (
                            outputs.sim_loss.item() / gradient_accumulation_steps
                        )

                # # 计算RDrop损失（如果启用了RDrop正则化）
                if args.use_rdrop:
                    rdrop_loss += (
                        outputs.rdrop_loss.item() / gradient_accumulation_steps
                    )
                
                # # 计算正标签损失（如果启用了正标签损失）
                if args.use_positive_loss:
                    positive_loss += (
                        outputs.positive_loss.item() / gradient_accumulation_steps
                    )

                # 优化器更新：当达到指定的梯度累积步数时进行参数更新
                if (
                    # 计算当前总步数
                    len(train_dataloader) * epoch + step + 1
                    # 检查是否达到累积步数
                ) % gradient_accumulation_steps == 0:

                    # accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    # 更新模型参数
                    optimizer.step()
                    # 更新学习率
                    lr_scheduler.step()
                    # 清空梯度
                    optimizer.zero_grad()
                    # 更新进度条
                    progress_bar.update(1)
                    # 增加已完成步数计数
                    completed_steps += 1
                    # 累加本轮损失
                    epoch_loss += bce_loss
                    # 累加本轮正标签损失
                    if args.use_positive_loss:
                        epoch_positive_loss += positive_loss
                    # 设置进度条显示的指标
                    progress_bar.set_postfix(
                        {
                            # 当前学习率
                            "lr": optimizer.param_groups[0]['lr'],
                            # 二元交叉熵损失
                            "bce_loss": bce_loss,
                            # 平均精度均值
                            "map": map,
                            # 引导数据的MAP
                            "guideline_map": guidance_map,
                            # 相似度损失
                            "sim_loss": sim_loss,
                            # R-Drop损失
                            "rdrop_loss": rdrop_loss,
                            # 正标签损失
                            "positive_loss": positive_loss,
                            # 检索特征损失
                            "retrieve_loss": retrieve_loss,
                        }
                    )
                    # 记录日志（如果使用SwanLab）
                    if args.use_swanlab:
                        accelerator.log(
                            {
                                "bce_loss": bce_loss,
                                "map": map,
                                "guideline_map": guidance_map,
                                "sim_loss": sim_loss,
                                "rdrop_loss": rdrop_loss,
                            },
                            # 当前步数
                            step=completed_steps,
                        )
                    # 重置损失和指标变量，为下一轮累积做准备   
                    bce_loss, sim_loss, rdrop_loss, positive_loss, retrieve_loss, map, guidance_map = (
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    )

            # Validation
            # 验证阶段
            # 设置模型为评估模式，这会关闭dropout等训练时特有的行为
            model.eval()
            # 初始化两个空列表，用于存储所有预测结果和真实标签
            all_preds = []
            all_labels = []
            # 遍历验证数据加载器中的每个批次，使用tqdm显示进度条
            for step, batch in tqdm(enumerate(dev_dataloader)):
                # 在不计算梯度的上下文中运行，节省内存和计算资源
                with torch.no_grad():
                    # 将批次数据传入模型，获取输出结果
                    # 根据use_gender和use_age参数决定是否添加性别和年龄特征到模型输入
                    if args.use_gender or args.use_age:
                        outputs: Output = model(**batch)
                    else:
                        outputs: Output = model(**batch)
                # 对模型输出的logits应用sigmoid函数，将结果转换为概率值
                preds = outputs.logits.sigmoid()
                # 将当前批次的预测结果添加到总列表中
                all_preds.append(preds)
                # 将当前批次的真实标签添加到总列表中
                all_labels.append(batch["label"])
            # 将所有批次的预测结果拼接成一个张量
            all_preds = torch.cat(all_preds)
            # 将所有批次的真实标签拼接成一个张量
            all_labels = torch.cat(all_labels)
            # 使用阈值0.5计算评估指标（如F1分数、精确率、召回率等）
            metrics = metric_with_threshold(all_preds, all_labels, threshold=0.5)
            # 计算无阈值的评估指标（如MAP、Precision@k等）并更新到metrics字典中
            metrics.update(
                metric_without_threshold(all_preds, all_labels, k_list=[5, 8, 15])
            )
            # 记录日志，提示当前轮次训练完成
            logger.info(f"epoch {epoch} finished")
            # 记录日志，显示验证数据集上的评估指标
            logger.info(f"dev dataset metrics: {metrics}")
            # 为所有指标名称添加"dev"前缀，以区分训练指标
            metrics = {"dev" + k: v for k, v in metrics.items()}
            # 添加本轮的平均BCE损失值到metrics字典中
            metrics.update({"bce_loss_epoch": epoch_loss / num_update_steps_per_epoch})
            # 添加当前学习率到metrics字典中
            # 使用优化器中的当前学习率，而不是调度器的学习率
            lr = optimizer.param_groups[0]['lr']
            metrics.update({"learning_rate": lr})
            # 添加正标签损失和实际权重信息（如果启用了正标签损失）
            if args.use_positive_loss:
                # 计算实际权重
                if epoch == 0:
                    actual_weight = args.positive_loss_alpha * 0.1  # 第一轮使用10%权重
                else:
                    actual_weight = args.positive_loss_alpha * min(1.0, (epoch + 1) / 10.0)  # 从10%逐渐增加到100%
                # 添加正标签损失（平均每步的损失）
                metrics.update({"positive_loss_epoch": epoch_positive_loss / num_update_steps_per_epoch})
                # 添加实际权重
                metrics.update({"positive_loss_actual_weight": actual_weight})
            # 如果启用了SwanLab可视化，则记录这些指标
            if args.use_swanlab:
                accelerator.log(metrics, step=epoch)
            # 将指标写入到CSV文件中保存
            write_metrics(
                "epoch={}".format(epoch), metrics, args.output_dir, "train_metrics.csv"
            )

    # Test
    # 测试阶段
    if accelerator.is_local_main_process:
        model.eval()
        all_preds = []
        all_labels = []
        all_topk_logits, all_topk_ids = [], []
        all_att_pos, all_att_value = [], []
        for step, batch in enumerate(tqdm(test_dataloader)):
            with torch.no_grad():
                # 根据use_gender和use_age参数决定是否添加性别和年龄特征到模型输入
                if args.use_gender or args.use_age:
                    outputs = model(**batch)
                else:
                    outputs = model(**batch)
                # (bs, k)
            preds = outputs.logits.sigmoid()
            all_preds.append(preds)
            all_labels.append(batch["label"])

            # 保存TopK结果（如果启用）
            if args.save_topk_results:
                # topk
                # (bs,k)
                topk_pred, topk_idx = model.get_topk_pred(outputs.logits)
                all_topk_logits.append(topk_pred)
                all_topk_ids.append(topk_idx)
                att_value, att_pos = model.get_max_att_weight_and_pos(
                    outputs.attention_weights
                )
                all_att_value.append(att_value)
                all_att_pos.append(att_pos)
            # break
        # (num_samples, num_labels)
        # 合并所有预测和标签
        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)

        # 合并TopK结果（如果启用）
        if args.save_topk_results:
            # topk: (num_samples, k)
            all_topk_logits = torch.cat(all_topk_logits)
            all_topk_ids = torch.cat(all_topk_ids)
            all_att_pos = torch.cat(all_att_pos)
            all_att_value = torch.cat(all_att_value)

        # 计算无阈值指标
        _ = metric_without_threshold(all_preds, all_labels, k_list=[5, 8, 15])
        logger.info(f"evaluation finished")
        logger.info(f"metrics: {_}")

        # get best threshold
        # 寻找最佳阈值（如果启用）
        if args.find_best_threshold:
            best_threshold = round(get_best_threshold(all_preds, all_labels), 2)
            logger.info(f"best threshold: {best_threshold}")
            metrics = metric_with_threshold(
                all_preds, all_labels, threshold=best_threshold
            )
            logger.info(f"metrics for best threshold: {metrics}")
            metrics.update(_)
            write_metrics(
                "best_threshold={}".format(best_threshold),
                metrics,
                args.output_dir,
                "test_metrics.csv",
            )
            metrics = {"test" + k: v for k, v in metrics.items()}
            if args.use_swanlab:
                accelerator.log(metrics, step=0)

        # 计算不同阈值下的指标
        thresholds = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
        for i, t in enumerate(thresholds):
            metrics = metric_with_threshold(all_preds, all_labels, threshold=t)
            logger.info(f"metrics for threshold {t}: {metrics}")
            metrics.update(_)
            write_metrics(
                "threshold={}".format(t), metrics, args.output_dir, "test_metrics.csv"
            )
            metrics = {"test" + k: v for k, v in metrics.items()}

            if args.use_swanlab:
                accelerator.log(metrics, step=i)

        # Save the model if training
        # 保存模型（如果训练）
        if args.output_dir is not None and args.num_train_epochs > 0:
            accelerator.wait_for_everyone()
            unwrapped_model = accelerator.unwrap_model(model)
            unwrapped_model.save_pretrained(
                args.output_dir, save_function=accelerator.save
            )
            accelerator.end_training()

        # For Long-tail Analysis
        # 长尾分析（如果启用）
        if args.save_group_results:
            # Metric by group
            """
            >500
            101-500
            51-100
            11-50
            1-10
            """
            group2metric = metric_by_group(
                all_preds, all_labels, group2mask, best_threshold
            )

            with open(f"{args.output_dir}/group_metrics.txt", "w") as f:
                for i, (group, metrics) in enumerate(group2metric.items()):
                    f1, precision, recall = (
                        metrics["f1"],
                        metrics["precision"],
                        metrics["recall"],
                    )
                    f.write(
                        f"Codes: {group}, f1: {f1}, precision: {precision}, recall: {recall}\n"
                    )
                    print(
                        f"Codes: {group}, f1: {f1}, precision: {precision}, recall: {recall}"
                    )
                    if args.use_swanlab:
                        accelerator.log(
                            {
                                f"test_f1_by_freq": f1,
                                f"test_prec_by_freq": precision,
                                f"test_recall_by_freq": recall,
                            },
                            step=i,
                        )

        # for Case Study
        if args.save_pred_results:
            save_pred_results(
                all_preds,
                all_labels,
                test_dataset,
                code2idx,
                idx2code,
                code_descriptions,
                output_dir=f"{args.output_dir}/results/",
                save_topk_results=args.save_topk_results,
                all_topk_logits=all_topk_logits,
                all_topk_ids=all_topk_ids,
                all_att_value=all_att_value,
                all_att_pos=all_att_pos,
            )


if __name__ == "__main__":
    main()
