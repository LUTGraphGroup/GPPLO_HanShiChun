import pickle
import os, sys
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import Counter
from datetime import datetime

# 添加项目根目录到Python路径
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, project_root)

from src.utils import write_pickle, read_pickle

# 加载患者信息文件，获取性别和出生日期信息
patients_df = pd.read_csv("data/raw_data/mimic3/PATIENTS.csv", dtype=str)
# 创建subject_id到性别的映射
subject2gender = {}
# 创建subject_id到出生日期的映射
subject2dob = {}
for i, row in tqdm(patients_df.iterrows(), desc="Loading patient information"):
    subject_id = row["SUBJECT_ID"]
    gender = row["GENDER"]
    dob = row["DOB"]
    subject2gender[subject_id] = gender
    subject2dob[subject_id] = dob

def calculate_age(dob_str, admit_str):
    """
    根据出生日期和入院时间计算年龄
    注意：MIMIC-3数据中的日期经过了时间偏移处理，需要特殊处理
    """
    try:
        # 解析日期字符串
        dob = datetime.strptime(dob_str.split()[0], "%Y-%m-%d")
        admit = datetime.strptime(admit_str.split()[0], "%Y-%m-%d")
        
        # 计算年龄（以年为单位）
        age = admit.year - dob.year
        
        # 如果入院月份小于出生月份，或者月份相同但日期小于出生日期，则年龄减1
        if (admit.month, admit.day) < (dob.month, dob.day):
            age -= 1
            
        # 处理MIMIC-3数据的时间偏移问题
        # 由于所有日期都被偏移了相同的年数，计算出的年龄应该是真实的
        # 但需要处理异常情况
        
        # 处理年龄异常值（如超过150岁或为负数）
        if age < 0 or age > 150:
            return None
            
        return age
    except:
        return None

def age_to_category(age):
    """
    将连续年龄值转换为年龄分层类别
    基于临床意义的分层方案：
    - 儿童期 (0-17岁)
    - 青年期 (18-39岁) 
    - 中年期 (40-64岁)
    - 老年期 (65-79岁)
    - 高龄期 (80+岁)
    """
    if age is None:
        return "Unknown"
    
    if age < 0:
        return "Unknown"
    elif age <= 17:
        return "child"
    elif age <= 39:
        return "young_adult"
    elif age <= 64:
        return "middle_age"
    elif age <= 79:
        return "elderly"
    else:
        return "very_elderly"

note_events = pd.read_csv("data/raw_data/mimic3/NOTEEVENTS.csv",dtype=str)

hadm_ids = []
for split in ["train", "dev", "test"]:
    split_df = pd.read_csv(f"data/splits/mimic3/{split}_full_hadm_ids.csv", header=None, dtype=str)
    hadm_ids.extend(split_df[0].tolist())
    print(split, len(split_df))

hadm2subject = {}
hadm2report = {hadm_id: [] for hadm_id in hadm_ids}
for i, row in tqdm(note_events.iterrows()):
    hadm_id, subject_id = row["HADM_ID"], row["SUBJECT_ID"]
    if hadm_id in hadm2report and row["CATEGORY"] == "Discharge summary":
        hadm2report[hadm_id].append(row["TEXT"])
        hadm2subject[hadm_id] = subject_id

def reformat(code, is_diag):
    """
    Put a period in the right place because the MIMIC-3 data files exclude them.
    Generally, procedure codes have dots after the first two digits,
    while diagnosis codes have dots after the first three digits.
    """
    # code = str(code)
    code = "".join(code.split("."))
    if is_diag:
        if code.startswith("E"):
            if len(code) > 4:
                code = code[:4] + "." + code[4:]
        else:
            if len(code) > 3:
                code = code[:3] + "." + code[3:]
    else:
        code = code[:2] + "." + code[2:]
    return code

dfproc = pd.read_csv(f"data/raw_data/mimic3/PROCEDURES_ICD.csv", dtype=str)

dfproc = pd.read_csv(f"data/raw_data/mimic3/PROCEDURES_ICD.csv")

dfdiag = pd.read_csv(f"data/raw_data/mimic3/DIAGNOSES_ICD.csv", dtype=str)
dfproc = pd.read_csv(
    f"data/raw_data/mimic3/PROCEDURES_ICD.csv", dtype=str
)

print(len(dfproc["ICD9_CODE"].unique()), len(dfdiag["ICD9_CODE"].unique()))

dfdiag["absolute_code"] = dfdiag["ICD9_CODE"].apply(lambda x: str(reformat(str(x), True)))
dfproc["absolute_code"] = dfproc["ICD9_CODE"].apply(lambda x: str(reformat(str(x), False)))

dfcodes = pd.concat([dfdiag, dfproc])

print(len(dfcodes["absolute_code"].unique()))

hadm2icd = {hadm_id: set() for hadm_id in hadm_ids}
for i, row in tqdm(dfcodes.iterrows()):
    hadm_id, icd_code = row["HADM_ID"], row["absolute_code"]
    if hadm_id in hadm2icd and icd_code != "nan":
        hadm2icd[hadm_id].add(icd_code)

for split in ["train", "dev", "test"]:
    split_df = pd.read_csv(f"data/splits/mimic3/{split}_full_hadm_ids.csv",header=None, dtype=str)
    split_hadm_ids = split_df[0].tolist()
    samples = []
    for hadm_id in split_hadm_ids:
        subject_id = hadm2subject[hadm_id]
        # 获取性别信息
        gender = subject2gender.get(subject_id, "Unknown")
        # 获取出生日期
        dob = subject2dob.get(subject_id, None)
        
        label = sorted(hadm2icd[hadm_id])
        reports = hadm2report[hadm_id]
        text = "\n".join(reports)
        
        # 从出院摘要中提取入院时间和出生日期，并计算年龄
        age = None
        age_category = "Unknown"  # 默认设置为Unknown
        extracted_dob = None  # 从NOTEEVENTS中提取的出生日期
        
        if reports:
            # 从第一个出院摘要中提取入院时间和出生日期
            first_report = reports[0]
            # 查找入院时间模式
            import re
            admit_match = re.search(r'Admission Date:\s*\[\*\*(\d{4}-\d{1,2}-\d{1,2})\*\*\]', first_report)
            
            # 查找出生日期模式（新增）
            dob_match = re.search(r'Date of Birth:\s*\[\*\*(\d{4}-\d{1,2}-\d{1,2})\*\*\]', first_report)
            
            if dob_match:
                extracted_dob = dob_match.group(1)
                # print(f"从NOTEEVENTS中提取到出生日期: {extracted_dob} (subject_id: {subject_id})")
            
            # 优先使用从NOTEEVENTS中提取的出生日期，如果不存在则使用PATIENTS.csv中的
            effective_dob = extracted_dob if extracted_dob else dob
            
            if effective_dob and admit_match:
                admit_date = admit_match.group(1)
                # 计算年龄
                age = calculate_age(effective_dob, admit_date)
                # 将连续年龄转换为年龄分层类别
                age_category = age_to_category(age)
                
                # 数据验证：比较PATIENTS.csv和NOTEEVENTS.csv中的出生日期
                # 标准化日期格式进行比较（忽略前导零的差异）
                if extracted_dob and dob:
                    # 标准化PATIENTS.csv中的日期格式（去除时间部分和前导零）
                    patients_dob_normalized = dob.split()[0]  # 只取日期部分
                    # 标准化NOTEEVENTS.csv中的日期格式（添加前导零）
                    import re
                    def normalize_date(date_str):
                        """标准化日期格式：YYYY-M-D -> YYYY-MM-DD"""
                        match = re.match(r'(\d{4})-(\d{1,2})-(\d{1,2})', date_str)
                        if match:
                            year, month, day = match.groups()
                            # 添加前导零
                            month = month.zfill(2)
                            day = day.zfill(2)
                            return f"{year}-{month}-{day}"
                        return date_str
                    
                    extracted_dob_normalized = normalize_date(extracted_dob)
                    
                    # 比较标准化后的日期
                    if extracted_dob_normalized != patients_dob_normalized:
                        print(f"警告: subject_id {subject_id} 的出生日期不一致:")
                        print(f"  PATIENTS.csv: {dob}")
                        print(f"  NOTEEVENTS.csv: {extracted_dob}")
                        print(f"  标准化后比较: {patients_dob_normalized} vs {extracted_dob_normalized}")
        
        # pickle: Dict
        sample = {}
        sample["subject_id"] = subject_id
        sample["hadm_id"] = hadm_id
        sample["text"] = text
        sample["label"] = label
        sample["gender"] = gender  # 添加性别特征
        sample["age"] = age  # 保留连续年龄值（用于分析）
        sample["age_category"] = age_category  # 添加年龄分层特征
        sample["extracted_dob"] = extracted_dob  # 从NOTEEVENTS中提取的出生日期
        sample["patients_dob"] = dob  # 从PATIENTS.csv中获取的出生日期
        samples.append(sample)
    
    # 调试：打印年龄分布
    ages = [s["age"] for s in samples if s["age"] is not None]
    if ages:
        print(f"{split} split: {len(ages)} samples with age information")
        print(f"Age range: {min(ages)} - {max(ages)}")
        print(f"Average age: {sum(ages)/len(ages):.1f}")
        
        # 统计各个年龄段的人数
        age_categories = [s["age_category"] for s in samples if s["age_category"] is not None]
        age_category_counts = Counter(age_categories)
        print(f"Age category distribution:")
        for category in ["child", "young_adult", "middle_age", "elderly", "very_elderly"]:
            count = age_category_counts.get(category, 0)
            print(f"  {category}: {count} patients")
    
    write_pickle(samples, f"data/mimic3/{split}.pkl")



full_labels = []
counter_per_split = {}
for split in ["train", "dev", "test"]:
    split_labels = []
    split_samples = read_pickle(f"data/mimic3/{split}.pkl")
    for sample in split_samples:
        labels = sample["label"]
        split_labels.extend(labels)
        full_labels.extend(labels)
    label_count = Counter(split_labels)
    counter_per_split[split] = label_count
label_count = Counter(full_labels)

df = pd.DataFrame(columns=["code", "total", "train", "dev", "test"])
for code, count in label_count.items():
    df.loc[len(df)] = pd.Series(
        {
            "code": code,
            "total": count,
            "train": counter_per_split["train"].get(code, 0),
            "dev": counter_per_split["dev"].get(code, 0),
            "test": counter_per_split["test"].get(code, 0),
        }
    )

df = df.sort_values(by="total", ascending=False)
df.to_csv("data/mimic3/distribution.csv", index=False)

# top50_codes = {
#     "401.9",
#     "38.93",
#     "428.0",
#     "427.31",
#     "414.01",
#     "96.04",
#     "96.6",
#     "584.9",
#     "250.00",
#     "96.71",
#     "272.4",
#     "518.81",
#     "99.04",
#     "39.61",
#     "599.0",
#     "530.81",
#     "96.72",
#     "272.0",
#     "285.9",
#     "88.56",
#     "244.9",
#     "486",
#     "38.91",
#     "285.1",
#     "36.15",
#     "276.2",
#     "496",
#     "99.15",
#     "995.92",
#     "V58.61",
#     "507.0",
#     "038.9",
#     "88.72",
#     "585.9",
#     "403.90",
#     "311",
#     "305.1",
#     "37.22",
#     "412",
#     "33.24",
#     "39.95",
#     "287.5",
#     "410.71",
#     "276.1",
#     "V45.81",
#     "424.0",
#     "45.13",
#     "V15.82",
#     "511.9",
#     "37.23",
# }

top50_codes = {
    "401.9",
    "38.93",
    "428.0",
    "427.31",
    "414.01",
    "96.04",
    "96.6",
    "584.9",
    "250.00",
    "96.71",
    "272.4",
    "518.81",
    "99.04",
    "39.61",
    "599.0",
    "530.81",
    "96.72",
    "272.0",
    "285.9",
    "88.56",
    "244.9",
    "486",
    "38.91",
    "285.1",
    "36.15",
    "276.2",
    "496",
    "99.15",
    "995.92",
    "V58.61",
    "507.0",
    "038.9",
    "88.72",
    "585.9",
    "403.90",
    "311",
    "305.1",
    "37.22",
    "412",
    "33.24",
    "39.95",
    "287.5",
    "410.71",
    "276.1",
    "V45.81",
    "424.0",
    "45.13",
    "V15.82",
    "511.9",
    "37.23",
}

for split in ["train", "dev", "test"]:
    split_df = pd.read_csv(
        f"data/splits/mimic3/{split}_50_hadm_ids.csv", header=None, dtype=str
    )
    split_hadm_ids = split_df[0].tolist()
    samples = []
    for hadm_id in split_hadm_ids:
        subject_id = hadm2subject[hadm_id]
        # 获取性别信息
        gender = subject2gender.get(subject_id, "Unknown")
        # 获取出生日期
        dob = subject2dob.get(subject_id, None)
        
        label = sorted(set(hadm2icd[hadm_id]) & top50_codes)
        reports = hadm2report[hadm_id]
        text = "\n".join(reports)
        
        # 从出院摘要中提取入院时间和出生日期，并计算年龄
        age = None
        age_category = "Unknown"  # 默认设置为Unknown
        extracted_dob = None  # 从NOTEEVENTS中提取的出生日期
        
        if reports:
            # 从第一个出院摘要中提取入院时间和出生日期
            first_report = reports[0]
            # 查找入院时间模式
            import re
            admit_match = re.search(r'Admission Date:\s*\[\*\*(\d{4}-\d{1,2}-\d{1,2})\*\*\]', first_report)
            
            # 查找出生日期模式（新增）
            dob_match = re.search(r'Date of Birth:\s*\[\*\*(\d{4}-\d{1,2}-\d{1,2})\*\*\]', first_report)
            
            if dob_match:
                extracted_dob = dob_match.group(1)
            
            # 优先使用从NOTEEVENTS中提取的出生日期，如果不存在则使用PATIENTS.csv中的
            effective_dob = extracted_dob if extracted_dob else dob
            
            if effective_dob and admit_match:
                admit_date = admit_match.group(1)
                # 计算年龄
                age = calculate_age(effective_dob, admit_date)
                # 将连续年龄转换为年龄分层类别
                age_category = age_to_category(age)
        
        # pickle: Dict
        sample = {}
        sample["subject_id"] = subject_id
        sample["hadm_id"] = hadm_id
        sample["text"] = text
        sample["label"] = label
        sample["gender"] = gender  # 添加性别特征
        sample["age"] = age  # 保留连续年龄值（用于分析）
        sample["age_category"] = age_category  # 添加年龄分层特征
        sample["extracted_dob"] = extracted_dob  # 从NOTEEVENTS中提取的出生日期
        sample["patients_dob"] = dob  # 从PATIENTS.csv中获取的出生日期
        samples.append(sample)
    write_pickle(samples, f"data/mimic3_50/{split}.pkl")

full_labels = []
counter_per_split = {}
for split in ["train", "dev", "test"]:
    split_labels = []
    split_samples = read_pickle(f"data/mimic3_50/{split}.pkl")
    for sample in split_samples:
        labels = sample["label"]
        split_labels.extend(labels)
        full_labels.extend(labels)
    label_count = Counter(split_labels)
    counter_per_split[split] = label_count
label_count = Counter(full_labels)

df = pd.DataFrame(columns=["code", "total", "train", "dev", "test"])
for code, count in label_count.items():
    df.loc[len(df)] = pd.Series(
        {
            "code": code,
            "total": count,
            "train": counter_per_split["train"].get(code, 0),
            "dev": counter_per_split["dev"].get(code, 0),
            "test": counter_per_split["test"].get(code, 0),
        }
    )
df = df.sort_values(by="train", ascending=False, ignore_index=True)
df.to_csv("data/mimic3_50/distribution.csv", index=False)

mimic3_codes = set()
for split in ["train", "dev", "test"]:
    split_samples = read_pickle(f"data/mimic3/{split}.pkl")
    for sample in split_samples:
        labels = sample["label"]
        mimic3_codes.update(labels)
mimic3_codes = sorted(
    mimic3_codes
)
print("mimic3_codes:", len(mimic3_codes))

# rerank, diag first, proc second
diag_codes, proc_codes = [], []
for code in mimic3_codes:
    coarse_code = code.split(".")[0]
    if len(coarse_code) >= 3:
        diag_codes.append(code)
    elif len(coarse_code) == 2:
        proc_codes.append(code)
mimic3_codes = diag_codes + proc_codes

icd_desc1 = pd.read_csv(
    "data/icd9/ICD9_descriptions.tsv",
    sep="\t",
    header=None,
    names=["code", "desc"],
)
icd_desc1["code"] = icd_desc1["code"].apply(lambda x: x.strip())
icd_desc1["desc"] = icd_desc1["desc"].apply(lambda x: x.strip().lower())
icd_desc1 = dict(zip(icd_desc1["code"], icd_desc1["desc"]))

icd_desc2 = {}
icd_diagnoses = pd.read_csv("data/icd9/d_icd_diagnoses.csv")
for i, row in icd_diagnoses.iterrows():
    if row["icd_version"] == 9:
        code = reformat(row["icd_code"], True)
        icd_desc2[code] = row["long_title"].lower()

icd_procedures = pd.read_csv("data/icd9/d_icd_procedures.csv")
for i, row in icd_procedures.iterrows():
    if row["icd_version"] == 9:
        code = reformat(row["icd_code"], False)
        icd_desc2[code] = row["long_title"].lower()

icd2desc = icd_desc1
icd2desc.update(icd_desc2)

# These codes are missing (maybe have been removed)
icd2desc.update(
    {
        "36.01": "removal of coronary artery obstruction and insertion of stent(s)",
        "36.02": "removal of coronary artery obstruction and insertion of stent(s)",
        "36.05": "removal of coronary artery obstruction and insertion of stent(s)",
        "719.70": "difficulty in walking",
    }
)
print("icd2desc:", len(icd2desc))

mimic3_code_df = pd.DataFrame(columns=["code", "desc"])
for code in mimic3_codes:
    desc = icd2desc.get(code, "")
    mimic3_code_df.loc[len(mimic3_code_df)] = pd.Series({"code": code, "desc": desc})
mimic3_code_df.to_csv(
    "data/mimic3/code_description.csv", sep="\t", index=False, encoding="utf-8"
)

extra_codes = set()
for code in mimic3_codes:
    coarse_code = code.split(".")[0]
    extra_codes.add(coarse_code)
extra_codes = extra_codes - set(mimic3_codes)
extra_codes = sorted(extra_codes)
print("extra_codes:", len(extra_codes))

mimic3_extra_code_df = pd.DataFrame(columns=["code", "desc"])
for code in extra_codes:
    desc = icd2desc.get(code, "")
    mimic3_extra_code_df.loc[len(mimic3_extra_code_df)] = pd.Series(
        {"code": code, "desc": desc}
    )
mimic3_extra_code_df.to_csv(
    "data/mimic3/extra_code_description.csv", sep="\t", index=False, encoding="utf-8"
)

top50_codes = ["401.9",
    "38.93",
    "428.0",
    "427.31",
    "414.01",
    "96.04",
    "96.6",
    "584.9",
    "250.00",
    "96.71",
    "272.4",
    "518.81",
    "99.04",
    "39.61",
    "599.0",
    "530.81",
    "96.72",
    "272.0",
    "285.9",
    "88.56",
    "244.9",
    "486",
    "38.91",
    "285.1",
    "36.15",
    "276.2",
    "496",
    "99.15",
    "995.92",
    "V58.61",
    "507.0",
    "038.9",
    "88.72",
    "585.9",
    "403.90",
    "311",
    "305.1",
    "37.22",
    "412",
    "33.24",
    "39.95",
    "287.5",
    "410.71",
    "276.1",
    "V45.81",
    "424.0",
    "45.13",
    "V15.82",
    "511.9",
    "37.23"]

mimic3_50_code_df = pd.DataFrame(columns=["code", "desc"])
for code in top50_codes:
    desc = icd2desc.get(code, "")
    mimic3_50_code_df.loc[len(mimic3_50_code_df)] = pd.Series({"code": code, "desc": desc})
mimic3_50_code_df.to_csv("data/mimic3_50/code_description.csv", sep="\t", index=False, encoding="utf-8")

top50_extra_codes = set()
for code in top50_codes:
    coarse_code = code.split(".")[0]
    top50_extra_codes.add(coarse_code)
top50_extra_codes = top50_extra_codes - set(top50_codes)
top50_extra_codes = sorted(top50_extra_codes)
print("top50_extra_codes:", len(top50_extra_codes))

top50_extra_code_df = pd.DataFrame(columns=["code", "desc"])
for code in top50_extra_codes:
    desc = icd2desc.get(code, "")
    top50_extra_code_df.loc[len(top50_extra_code_df)] = pd.Series(
        {"code": code, "desc": desc}
    )
top50_extra_code_df.to_csv(
    "data/mimic3_50/extra_code_description.csv", sep="\t", index=False, encoding="utf-8"
)

diag1 = pd.read_csv("data/icd9/diagnosis_list1.tsv", sep="\t", header=None)
diag2 = pd.read_csv("data/icd9/diagnosis_list2.tsv", sep="\t", header=None)
proc = pd.read_csv("data/icd9/procedure_list.tsv", sep="\t", header=None)

group2def = {}
for df in [diag1, diag2, proc]:
    for i, row in df.iterrows():
        group2def[row[0]] = row[1]

def if_code_in_group(code, group_list):
    try:
        if code[0] == "E":
            group_list = [group for group in group_list if group[0] == "E"]
        elif code[0] == "V":
            group_list = [group for group in group_list if group[0] == "V"]
        else:
            group_list = [
                group for group in group_list if group[0] != "E" and group[0] != "V"
            ]
        for group in group_list:
            start, end = group.split("-")
            if code[0] == "E" or code[0] == "V":
                code_ = code[1:]
                start, end = start[1:], end[1:]
            else:
                code_ = code
            code_ = int(code_)
            start, end = int(start), int(end)
            if code_ >= start and code_ <= end:
                return group
    except:
        print(code)

mimic3_diag1, mimic3_diag2, mimic3_proc = set(), set(), set()
code_in_group = pd.DataFrame(columns=["code", "code1", "diag1", "diag2", "proc"])
code_in_group["code"] = mimic3_codes
for i, code in enumerate(mimic3_codes):
    raw_code = code
    code = raw_code.split(".")[0]
    if code != raw_code:
        code_in_group.loc[i, "code1"] = code
    if len(code) == 2:
        group = if_code_in_group(code, proc[0])
        mimic3_proc.add(group)
        code_in_group.loc[i, "proc"] = group
    else:
        group = if_code_in_group(code, diag1[0])
        mimic3_diag1.add(group)
        code_in_group.loc[i, "diag1"] = group
        group = if_code_in_group(code, diag2[0])
        mimic3_diag2.add(group)
        code_in_group.loc[i, "diag2"] = group
mimic3_diag1, mimic3_diag2, mimic3_proc = (
    sorted(mimic3_diag1),
    sorted(mimic3_diag2),
    sorted(mimic3_proc),
)
code_in_group.to_csv("data/mimic3/code_hierarchy.csv", sep="\t", index=False)

group_list = mimic3_diag1 + mimic3_diag2 + mimic3_proc
df = pd.DataFrame(group_list, columns=["group"])
df["name"] = df["group"].apply(lambda x: group2def[x])
df.to_csv("data/mimic3/group_description.csv", sep="\t", index=False)

mimic3_diag1, mimic3_diag2, mimic3_proc = set(), set(), set()
code_in_group = pd.DataFrame(columns=["code", "code1", "diag1", "diag2", "proc"])
code_in_group["code"] = top50_codes
for i, code in enumerate(top50_codes):
    raw_code = code
    code = raw_code.split(".")[0]
    if code != raw_code:
        code_in_group.loc[i, "code1"] = code
    if len(code) == 2:
        group = if_code_in_group(code, proc[0])
        mimic3_proc.add(group)
        code_in_group.loc[i, "proc"] = group
    else:
        group = if_code_in_group(code, diag1[0])
        mimic3_diag1.add(group)
        code_in_group.loc[i, "diag1"] = group
        group = if_code_in_group(code, diag2[0])
        mimic3_diag2.add(group)
        code_in_group.loc[i, "diag2"] = group
mimic3_diag1, mimic3_diag2, mimic3_proc = (
    sorted(mimic3_diag1),
    sorted(mimic3_diag2),
    sorted(mimic3_proc),
)
code_in_group.to_csv("data/mimic3_50/code_hierarchy.csv", sep="\t", index=False)

group_list = mimic3_diag1 + mimic3_diag2 + mimic3_proc
df = pd.DataFrame(group_list, columns=["group"])
df["name"] = df["group"].apply(lambda x: group2def[x])
df.to_csv("data/mimic3_50/group_description.csv", sep="\t", index=False)


