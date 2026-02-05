# MIMIC-IV 数据预处理脚本
# 该脚本用于处理MIMIC-IV数据库中的医疗记录和ICD编码数据
# 主要功能包括：加载数据、清洗、格式化ICD编码、合并文本和编码数据、文本预处理等

import logging
import random
import re
import pickle
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from typing import Optional

# from prepare_data.utils import (
#     TextPreprocessor,
#     load_gz_file_into_df,
#     preprocess_documents,
#     reformat_code_dataframe,
#     reformat_icd,
# )

# from src.settings import (
#     DATA_DIRECTORY_MIMICIV_ICD9,
#     DATA_DIRECTORY_MIMICIV_ICD10,
#     DOWNLOAD_DIRECTORY_MIMICIV,
#     DOWNLOAD_DIRECTORY_MIMICIV_NOTE,
#     ID_COLUMN,
#     SUBJECT_ID_COLUMN,
#     TARGET_COLUMN,
#     TEXT_COLUMN,
# )

DATA_DIRECTORY_MIMICIV_ICD9 = r"D:\001-git\GKI-ICD-Private\data\mimic4_icd9"
DATA_DIRECTORY_MIMICIV_ICD10 = r"D:\001-git\GKI-ICD-Private\data\mimic4_icd10"

DOWNLOAD_DIRECTORY_MIMICIV = r"E:\mimic-iv-2.2"  # Path to the MIMIC-IV data. Example: ~/physionet.org/files/mimiciv/2.2
DOWNLOAD_DIRECTORY_MIMICIV_NOTE = r"E:\mimic-iv-2.2"  # Path to the MIMIC-IV-Note data. Example: ~/physionet.org/files/mimic-iv-note/2.2

ID_COLUMN = "hadm_id"
TEXT_COLUMN = "text"
TARGET_COLUMN = "label"
SUBJECT_ID_COLUMN = "subject_id"


class TextPreprocessor:
    def __init__(
        self,
        lower: bool = True,
        remove_special_characters_mullenbach: bool = True,
        remove_special_characters: bool = False,
        remove_digits: bool = True,
        remove_accents: bool = False,
        remove_brackets: bool = False,
        convert_danish_characters: bool = False,
    ) -> None:
        self.lower = lower
        self.remove_special_characters_mullenbach = remove_special_characters_mullenbach
        self.remove_digits = remove_digits
        self.remove_accents = remove_accents
        self.remove_special_characters = remove_special_characters
        self.remove_brackets = remove_brackets
        self.convert_danish_characters = convert_danish_characters

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.lower:
            df[TEXT_COLUMN] = df[TEXT_COLUMN].str.lower()
        if self.convert_danish_characters:
            df[TEXT_COLUMN] = df[TEXT_COLUMN].str.replace("å", "aa", regex=True)
            df[TEXT_COLUMN] = df[TEXT_COLUMN].str.replace("æ", "ae", regex=True)
            df[TEXT_COLUMN] = df[TEXT_COLUMN].str.replace("ø", "oe", regex=True)
        if self.remove_accents:
            df[TEXT_COLUMN] = df[TEXT_COLUMN].str.replace("é|è|ê", "e", regex=True)
            df[TEXT_COLUMN] = df[TEXT_COLUMN].str.replace("á|à|â", "a", regex=True)
            df[TEXT_COLUMN] = df[TEXT_COLUMN].str.replace("ô|ó|ò", "o", regex=True)
        if self.remove_brackets:
            df[TEXT_COLUMN] = df[TEXT_COLUMN].str.replace(r"\\[[^]]*\\]", "", regex=True)
        if self.remove_special_characters:
            df[TEXT_COLUMN] = df[TEXT_COLUMN].str.replace("\n|/|-", " ", regex=True)
            df[TEXT_COLUMN] = df[TEXT_COLUMN].str.replace(
                "[^a-zA-Z0-9 ]", "", regex=True
            )
        if self.remove_special_characters_mullenbach:
            df[TEXT_COLUMN] = df[TEXT_COLUMN].str.replace(
                "[^A-Za-z0-9]+", " ", regex=True
            )
        if self.remove_digits:
            df[TEXT_COLUMN] = df[TEXT_COLUMN].str.replace(r"(\\s\\d+)+\\s", " ", regex=True)

        df[TEXT_COLUMN] = df[TEXT_COLUMN].str.replace(r"\\s+", " ", regex=True)
        df[TEXT_COLUMN] = df[TEXT_COLUMN].str.strip()
        return df

def load_gz_file_into_df(path: Path, dtype: Optional[dict] = None):
    """Reads the notes from a path into a dataframe. Saves the file as a feather file."""
    download_dir = path.parents[0]
    stemmed_filename = path.name.split(".")[0]
    if (download_dir / f"{stemmed_filename}.feather").is_file():
        logging.info(
            f"{stemmed_filename}.feather already exists, loading data from {stemmed_filename}.feather into a pandas dataframe."
        )
        return pd.read_feather(download_dir / f"{stemmed_filename}.feather")

    logging.info(
        f"Loading data from {stemmed_filename}.csv.gz into a pandas dataframe. This may take a while..."
    )
    file = pd.read_csv(
        download_dir / f"{stemmed_filename}.csv.gz", compression="gzip", dtype=dtype
    )
    file.to_feather(download_dir / f"{stemmed_filename}.feather")

    return file

def preprocess_documents(
    df: pd.DataFrame, preprocessor: TextPreprocessor
) -> pd.DataFrame:
    # Use pandas directly instead of vaex
    df = preprocessor(df)
    df["num_words"] = df[TEXT_COLUMN].str.count(" ") + 1
    df["num_targets"] = df[TARGET_COLUMN].apply(len)
    return df

def reformat_code_dataframe(row: pd.DataFrame, col: str) -> pd.Series:
    """Takes a dataframe and a column name and returns a series with the column name and a list of codes.

    Example:
        Input:

                subject_id  hadm_id     icd9_diag
        608           2   163353     V3001
        609           2   163353      V053
        610           2   163353      V290

        Output:

        icd9_diag    [V053, V290, V3001]

    Args:
        row (pd.DataFrame): Dataframe with a column of codes.
        col (str): column name of the codes.

    Returns:
        pd.Series: Series with the column name and a list of codes.
    """
    return pd.Series({col: row[col].sort_values().tolist()})

def reformat_icd10(code: str, is_diag: bool) -> str:
    """
    Put a period in the right place because the MIMIC-3 data files exclude them.
    Generally, procedure codes have dots after the first two digits,
    while diagnosis codes have dots after the first three digits.
    """
    code = "".join(code.split("."))
    if not is_diag:
        return code
    return code[:3] + "." + code[3:]


def reformat_icd9(code: str, is_diag: bool) -> str:
    """
    Put a period in the right place because the MIMIC-3 data files exclude them.
    Generally, procedure codes have dots after the first two digits,
    while diagnosis codes have dots after the first three digits.
    """
    code = "".join(code.split("."))
    if is_diag:
        if code.startswith("E"):
            if len(code) > 4:
                return code[:4] + "." + code[4:]
        else:
            if len(code) > 3:
                return code[:3] + "." + code[3:]
    else:
        if len(code) > 2:
            return code[:2] + "." + code[2:]
    return code


def reformat_icd(code: str, version: int, is_diag: bool) -> str:
    """format icd code depending on version"""
    if version == 9:
        return reformat_icd9(code, is_diag)
    elif version == 10:
        return reformat_icd10(code, is_diag)
    else:
        raise ValueError("version must be 9 or 10")

def filter_codes(df: pd.DataFrame, columns: list[str], min_count: int) -> pd.DataFrame:
    """过滤编码数据框，只保留出现次数达到最小阈值的编码
    
    该函数用于过滤掉出现频率过低的ICD编码，以提高模型训练效果

    Args:
        df (pd.DataFrame): 包含ICD编码的数据框
        columns (list[str]): 包含编码的列名列表
        min_count (int): 编码必须出现的最小次数

    Returns:
        pd.DataFrame: 过滤后的数据框
    """
    for col in columns:
        # 统计每个编码在所有记录中出现的总次数
        code_counts = Counter([code for codes in df[col] for code in codes])
        
        # 只保留出现次数达到阈值的编码
        codes_to_keep = set(
            code for code, count in code_counts.items() if count >= min_count
        )
        
        # 过滤掉低频编码
        df[col] = df[col].apply(lambda x: [code for code in x if code in codes_to_keep])
        
        # 输出过滤前后的编码数量统计
        print(f"Number of unique codes in {col} before filtering: {len(code_counts)}")
        print(f"Number of unique codes in {col} after filtering: {len(codes_to_keep)}")

    return df


def parse_codes_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """解析ICD编码数据框
    
    对原始ICD编码数据进行清洗和格式化处理
    """
    # 删除ICD编码为空的行
    df = df.dropna(subset=["icd_code"])
    
    # 去除重复的编码记录（同一住院记录中的相同编码）
    df = df.drop_duplicates(subset=[ID_COLUMN, "icd_code"])
    
    # 按患者、住院记录和ICD版本分组，重新格式化编码数据框
    df = (
        df.groupby([SUBJECT_ID_COLUMN, ID_COLUMN, "icd_version"])
        .apply(partial(reformat_code_dataframe, col="icd_code"), include_groups=False)
        .reset_index()
    )
    return df


def extract_gender_from_text(text, subject_id=None, patients_gender_map=None):
    """从医疗记录文本中提取性别信息
    
    Args:
        text (str): 医疗记录文本
        subject_id (int): 患者ID，用于备用性别信息
        patients_gender_map (dict): 患者ID到性别的映射
        
    Returns:
        str: 性别信息 ("M", "F", 或 "Unknown")
    """
    if not isinstance(text, str):
        return "Unknown"
    
    # 从文本中提取性别信息
    gender_pattern = re.compile(r'Sex:\s*(F|M)', re.IGNORECASE)
    match = gender_pattern.search(text)
    if match:
        return match.group(1).upper()
    
    # 如果文本中没有找到性别信息，使用患者信息作为备用
    if subject_id and patients_gender_map:
        return patients_gender_map.get(subject_id, "Unknown")
    
    return "Unknown"


def write_pickle(data, filepath):
    """将数据写入pickle文件
    
    Args:
        data: 要保存的数据
        filepath: 文件路径
    """
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)


def parse_notes_dataframe(df: pd.DataFrame, patients_gender_map: dict = None) -> pd.DataFrame:
    """解析医疗记录文本数据框
    
    对出院记录等医疗文本数据进行清洗和格式化处理
    """
    # 删除文本内容为空的行
    df = df.dropna(subset=[TEXT_COLUMN])
    
    # 去除重复的文本记录（同一住院记录中的相同文本）
    df = df.drop_duplicates(subset=[ID_COLUMN, TEXT_COLUMN])
    
    # 从文本中提取性别信息，使用患者信息作为备用
    df["gender"] = df.apply(
        lambda row: extract_gender_from_text(
            row[TEXT_COLUMN], 
            row[SUBJECT_ID_COLUMN], 
            patients_gender_map
        ), 
        axis=1
    )
    
    return df


# 配置参数
MIN_TARGET_COUNT = 10  # 编码必须出现的最小次数阈值，用于过滤低频编码

# 初始化文本预处理器
preprocessor = TextPreprocessor(
    lower=True,  # 转换为小写
    remove_special_characters_mullenbach=True,  # 使用Mullenbach方法去除特殊字符
    remove_special_characters=False,  # 不额外去除特殊字符
    remove_digits=True,  # 去除数字
    remove_accents=False,  # 不去除重音符号
    remove_brackets=False,  # 不去除括号
    convert_danish_characters=False,  # 不转换丹麦字符
)

# 设置随机种子以确保结果可重现
random.seed(10)

# 数据下载说明（需要PhysioNet许可证）
# 获取许可证后，使用以下命令下载数据集：
# wget -r -N -c -np --user <your_physionet_user_name> --ask-password https://physionet.org/files/mimiciii/1.4/
# 将DOWNLOAD_DIRECTORY路径更改为下载MIMIC-III的路径

# 配置日志
logging.basicConfig(level=logging.INFO)

# 设置输入和输出目录路径
# 医疗记录数据目录
download_dir_note = Path(DOWNLOAD_DIRECTORY_MIMICIV_NOTE)
# ICD编码数据目录
download_dir = Path(DOWNLOAD_DIRECTORY_MIMICIV)

# 输出目录 - ICD9版本
output_dir_icd9 = Path(DATA_DIRECTORY_MIMICIV_ICD9)
output_dir_icd9.mkdir(parents=True, exist_ok=True)

# 输出目录 - ICD10版本
output_dir_icd10 = Path(DATA_DIRECTORY_MIMICIV_ICD10)
output_dir_icd10.mkdir(parents=True, exist_ok=True)

# 加载原始数据
# 加载出院记录文本数据
mimic_notes = load_gz_file_into_df(download_dir_note / "note/discharge.csv.gz")

# 加载患者信息作为性别信息的备用来源
print("加载患者信息...")
patients_df = load_gz_file_into_df(download_dir / "hosp/patients.csv.gz")
patients_gender_map = dict(zip(patients_df['subject_id'], patients_df['gender']))

# 加载手术操作ICD编码数据，确保ICD编码列为字符串类型
mimic_proc = load_gz_file_into_df(
    download_dir / "hosp/procedures_icd.csv.gz", dtype={"icd_code": str}
)

# 加载诊断ICD编码数据，确保ICD编码列为字符串类型
mimic_diag = load_gz_file_into_df(
    download_dir / "hosp/diagnoses_icd.csv.gz", dtype={"icd_code": str}
)

# 格式化ICD编码 - 添加小数点
# 对手术操作编码进行格式化处理
mimic_proc["icd_code"] = mimic_proc.apply(
    lambda row: reformat_icd(
        code=row["icd_code"], version=row["icd_version"], is_diag=False
    ),
    axis=1,
)

# 对诊断编码进行格式化处理
mimic_diag["icd_code"] = mimic_diag.apply(
    lambda row: reformat_icd(
        code=row["icd_code"], version=row["icd_version"], is_diag=True
    ),
    axis=1,
)


# 处理编码和文本数据
# 解析手术操作编码数据框
mimic_proc = parse_codes_dataframe(mimic_proc)
# 解析诊断编码数据框
mimic_diag = parse_codes_dataframe(mimic_diag)
# 解析医疗记录文本数据框，包含性别信息
mimic_notes = parse_notes_dataframe(mimic_notes, patients_gender_map)

# 将编码和文本数据合并为ICD9和ICD10版本的数据框
# 分离ICD9版本的手术操作编码数据
mimic_proc_9 = mimic_proc[mimic_proc["icd_version"] == 9]
mimic_proc_9 = mimic_proc_9.rename(columns={"icd_code": "icd9_proc"})

# 分离ICD10版本的手术操作编码数据
mimic_proc_10 = mimic_proc[mimic_proc["icd_version"] == 10]
mimic_proc_10 = mimic_proc_10.rename(columns={"icd_code": "icd10_proc"})

# 分离ICD9版本的诊断编码数据
mimic_diag_9 = mimic_diag[mimic_diag["icd_version"] == 9]
mimic_diag_9 = mimic_diag_9.rename(columns={"icd_code": "icd9_diag"})

# 分离ICD10版本的诊断编码数据
mimic_diag_10 = mimic_diag[mimic_diag["icd_version"] == 10]
mimic_diag_10 = mimic_diag_10.rename(columns={"icd_code": "icd10_diag"})

# 合并ICD9版本的数据：医疗记录 + 手术编码 + 诊断编码
mimiciv_9 = mimic_notes.merge(
    mimic_proc_9[[ID_COLUMN, "icd9_proc"]], on=ID_COLUMN, how="left"
)
mimiciv_9 = mimiciv_9.merge(
    mimic_diag_9[[ID_COLUMN, "icd9_diag"]], on=ID_COLUMN, how="left"
)

# 合并ICD10版本的数据：医疗记录 + 手术编码 + 诊断编码
mimiciv_10 = mimic_notes.merge(
    mimic_proc_10[[ID_COLUMN, "icd10_proc"]], on=ID_COLUMN, how="left"
)
mimiciv_10 = mimiciv_10.merge(
    mimic_diag_10[[ID_COLUMN, "icd10_diag"]], on=ID_COLUMN, how="left"
)

# 删除没有编码的医疗记录（既无手术编码也无诊断编码）
mimiciv_9 = mimiciv_9.dropna(subset=["icd9_proc", "icd9_diag"], how="all")
mimiciv_10 = mimiciv_10.dropna(subset=["icd10_proc", "icd10_diag"], how="all")

# 将NaN值转换为空列表（用于处理没有编码的记录）
mimiciv_9["icd9_proc"] = mimiciv_9["icd9_proc"].apply(
    lambda x: [] if x is np.nan else x
)
mimiciv_9["icd9_diag"] = mimiciv_9["icd9_diag"].apply(
    lambda x: [] if x is np.nan else x
)
mimiciv_10["icd10_proc"] = mimiciv_10["icd10_proc"].apply(
    lambda x: [] if x is np.nan else x
)
mimiciv_10["icd10_diag"] = mimiciv_10["icd10_diag"].apply(
    lambda x: [] if x is np.nan else x
)

# 过滤低频编码
mimiciv_9 = filter_codes(mimiciv_9, ["icd9_proc", "icd9_diag"], MIN_TARGET_COUNT)
mimiciv_10 = filter_codes(mimiciv_10, ["icd10_proc", "icd10_diag"], MIN_TARGET_COUNT)

# 定义目标变量 - 合并手术和诊断编码作为多标签分类目标
print("合并ICD9和ICD10版本的手术和诊断编码")
mimiciv_9[TARGET_COLUMN] = mimiciv_9["icd9_proc"] + mimiciv_9["icd9_diag"]
mimiciv_10[TARGET_COLUMN] = mimiciv_10["icd10_proc"] + mimiciv_10["icd10_diag"]

# 删除没有目标编码的记录
print("删除没有目标编码的记录")
mimiciv_9 = mimiciv_9[mimiciv_9[TARGET_COLUMN].apply(lambda x: len(x) > 0)]
mimiciv_10 = mimiciv_10[mimiciv_10[TARGET_COLUMN].apply(lambda x: len(x) > 0)]

# 删除单独的编码列，只保留合并后的label列（与prepare_mimic4.py保持一致）
print("删除单独的编码列，保留合并后的label列")
mimiciv_9 = mimiciv_9[[ID_COLUMN, SUBJECT_ID_COLUMN, TEXT_COLUMN, TARGET_COLUMN, "gender"]]
mimiciv_10 = mimiciv_10[[ID_COLUMN, SUBJECT_ID_COLUMN, TEXT_COLUMN, TARGET_COLUMN, "gender"]]

# 重置索引
print("重置索引")
mimiciv_9 = mimiciv_9.reset_index(drop=True)
mimiciv_10 = mimiciv_10.reset_index(drop=True)

# 文本预处理 - 对医疗记录进行标准化处理、
# print("对医疗记录进行标准化处理")
# mimiciv_9 = preprocess_documents(df=mimiciv_9, preprocessor=preprocessor)
# mimiciv_10 = preprocess_documents(df=mimiciv_10, preprocessor=preprocessor)

# 保存处理后的数据到磁盘
print("保存处理后的数据到磁盘")
mimiciv_9.to_feather(output_dir_icd9 / "mimiciv_icd9.feather")
mimiciv_10.to_feather(output_dir_icd10 / "mimiciv_icd10.feather")

# 创建与prepare_mimic4.py相同的pkl文件结构
print("创建pkl文件结构...")

# 加载分割文件
print("加载分割文件...")
splits_info = {}
for version in ["icd9", "icd10"]:
    splits_info[version] = {}
    for split in ["train", "dev", "test"]:
        split_file = Path(f"data/splits/mimic4_{version}/{split}_full_hadm_ids.csv")
        if split_file.exists():
            split_df = pd.read_csv(split_file, header=None)
            splits_info[version][split] = split_df[0].tolist()
            print(f"Loaded {split} split for {version}: {len(splits_info[version][split])} samples")
        else:
            print(f"Warning: Split file not found: {split_file}")
            splits_info[version][split] = []

# 创建ICD-9的pkl文件
print("创建ICD-9 pkl文件...")
for split in ["train", "dev", "test"]:
    if splits_info["icd9"][split]:
        # 根据分割的hadm_id筛选数据
        split_data = mimiciv_9[mimiciv_9[ID_COLUMN].isin(splits_info["icd9"][split])]
        
        # 转换为与prepare_mimic4.py相同的格式
        samples = []
        for _, row in split_data.iterrows():
            sample = {
                "subject_id": row[SUBJECT_ID_COLUMN],
                "hadm_id": row[ID_COLUMN],
                "text": row[TEXT_COLUMN],
                "label": row[TARGET_COLUMN],
                "gender": row["gender"]
            }
            samples.append(sample)
        
        # 保存pkl文件
        pkl_file = output_dir_icd9 / f"{split}.pkl"
        write_pickle(samples, pkl_file)
        print(f"Created {split}.pkl for ICD-9: {len(samples)} samples")

# 创建ICD-10的pkl文件
print("创建ICD-10 pkl文件...")
for split in ["train", "dev", "test"]:
    if splits_info["icd10"][split]:
        # 根据分割的hadm_id筛选数据
        split_data = mimiciv_10[mimiciv_10[ID_COLUMN].isin(splits_info["icd10"][split])]
        
        # 转换为与prepare_mimic4.py相同的格式
        samples = []
        for _, row in split_data.iterrows():
            sample = {
                "subject_id": row[SUBJECT_ID_COLUMN],
                "hadm_id": row[ID_COLUMN],
                "text": row[TEXT_COLUMN],
                "label": row[TARGET_COLUMN],
                "gender": row["gender"]
            }
            samples.append(sample)
        
        # 保存pkl文件
        pkl_file = output_dir_icd10 / f"{split}.pkl"
        write_pickle(samples, pkl_file)
        print(f"Created {split}.pkl for ICD-10: {len(samples)} samples")

# 统计性别信息
print("统计性别信息...")
unknown_gender_patients_9 = mimiciv_9[mimiciv_9["gender"] == "Unknown"][SUBJECT_ID_COLUMN].unique().tolist()
unknown_gender_patients_10 = mimiciv_10[mimiciv_10["gender"] == "Unknown"][SUBJECT_ID_COLUMN].unique().tolist()

# 合并未知性别患者列表
all_unknown_patients = list(set(unknown_gender_patients_9 + unknown_gender_patients_10))
all_unknown_patients.sort()

# 保存未知性别患者列表
if all_unknown_patients:
    unknown_patients_file = output_dir_icd9.parent / "mimic4_unknown_gender_patients.txt"
    with open(unknown_patients_file, "w") as f:
        for patient_id in all_unknown_patients:
            f.write(f"{patient_id}\n")
    print(f"发现 {len(all_unknown_patients)} 名性别未知的患者")
    print(f"未知性别患者列表已保存到: {unknown_patients_file}")
else:
    print("所有患者都有已知的性别信息")

# 保存数据集统计信息
print("保存数据集统计信息...")
info_file = output_dir_icd9.parent / "mimic4_dataset_info.txt"
with open(info_file, "w") as f:
    f.write("MIMIC-IV Dataset Preparation Information\n")
    f.write("=" * 50 + "\n\n")
    
    # ICD-9 数据集信息
    f.write("ICD-9 Dataset Information:\n")
    f.write(f"- 总样本数: {len(mimiciv_9)}\n")
    f.write(f"- 男性患者数: {len(mimiciv_9[mimiciv_9['gender'] == 'M'])}\n")
    f.write(f"- 女性患者数: {len(mimiciv_9[mimiciv_9['gender'] == 'F'])}\n")
    f.write(f"- 性别未知患者数: {len(mimiciv_9[mimiciv_9['gender'] == 'Unknown'])}\n")
    f.write(f"- 唯一ICD编码数: {len(set([code for codes in mimiciv_9[TARGET_COLUMN] for code in codes]))}\n\n")
    
    # ICD-10 数据集信息
    f.write("ICD-10 Dataset Information:\n")
    f.write(f"- 总样本数: {len(mimiciv_10)}\n")
    f.write(f"- 男性患者数: {len(mimiciv_10[mimiciv_10['gender'] == 'M'])}\n")
    f.write(f"- 女性患者数: {len(mimiciv_10[mimiciv_10['gender'] == 'F'])}\n")
    f.write(f"- 性别未知患者数: {len(mimiciv_10[mimiciv_10['gender'] == 'Unknown'])}\n")
    f.write(f"- 唯一ICD编码数: {len(set([code for codes in mimiciv_10[TARGET_COLUMN] for code in codes]))}\n\n")
    
    # 性别统计汇总
    f.write("Gender Statistics Summary:\n")
    f.write(f"- 总未知性别患者数: {len(all_unknown_patients)}\n")
    f.write(f"- ICD-9未知性别患者数: {len(unknown_gender_patients_9)}\n")
    f.write(f"- ICD-10未知性别患者数: {len(unknown_gender_patients_10)}\n")

print(f"数据集统计信息已保存到: {info_file}")
print("数据预处理完成！")
