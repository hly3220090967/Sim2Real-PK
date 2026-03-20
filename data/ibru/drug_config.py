"""
伊布替尼(Ibrutinib)药物特定配置模块
迁移到其他药物时，修改此文件即可
"""


path_name = "ibru"
TIME_SERIES_CONFIG = {
    "step": 0.5,                    # 时间步长(小时)
    "time_max": 216,                # 最大时间点(小时)
    "pre_first_start": 50.0,        # 首次给药前起始"伪时间"
    "pre_first_cap": 80.0,          # 首次给药前"伪时间"上限
}
COVARIATE_CONFIG = {
    "meal": {"values": [0, 1]},                                # 分类变量：0或1
    "CYP3Ai": {"values": [0, 1]},                                # 分类变量：0或1
}

# =========================
# 2) population 侧：读取 + CYP3Ai（你给的逻辑）+ 类型清洗（先不对数值做终插补）
# =========================
# 你模型需要的列
population_columns = [ 
    "CREAT", "BUN","K","ALT", "AST", "ALP", "BILI", "RBC", "HGB", "SODIUM", "CA",
    "IGG", "IGA", "IGM", "GLUC", "LDH", "PLAT", "WBC", "WEIGHT",
    "PIOGUTAZONE", "DEXAMETHASONE", "METHYLPREDNISOLONE", "PREDNISOLONE",
    "PREDNISONE", "CICLOSPORIN", "KETOCONAZOLE", "VORICONAZOLE", "SIROLIMUS",
    "TACROLIMUS", "DILTIAZEM", "FLUCONAZOLE",
    "ERYTHROMYCIN", "AMIODARONE", "AMLODIPINE", "GABAPENTIN", "CIPROFLOXACIN",
    "POSACONAZOLE", "MICONAZOLE", "RANITIDINE", "IMATINIB", "SEX", "meal", "CYP3Ai"
]

# 二元药物列（0/1）
med_binary_cols = [
    "PIOGUTAZONE","DEXAMETHASONE","METHYLPREDNISOLONE","PREDNISOLONE",
    "PREDNISONE","CICLOSPORIN","KETOCONAZOLE","VORICONAZOLE","SIROLIMUS",
    "TACROLIMUS","DILTIAZEM","FLUCONAZOLE","ERYTHROMYCIN","AMIODARONE",
    "AMLODIPINE","GABAPENTIN","CIPROFLOXACIN","POSACONAZOLE","MICONAZOLE",
    "RANITIDINE","IMATINIB"
]

# 数值实验室/体重列（后面用训练集中位数插补）
numeric_lab_cols = [
    "CREAT","BUN","K","ALT","AST","ALP","BILI","RBC","HGB","SODIUM","CA",
    "IGG","IGA","IGM","GLUC","LDH","PLAT","WBC","WEIGHT"
]

# 并用药物清单 Concomitant medication（用于生成 CYP3Ai）
CONCOMITANT_MEDICATION = [
    "CICLOSPORIN","KETOCONAZOLE","VORICONAZOLE","DILTIAZEM","FLUCONAZOLE",
    "ERYTHROMYCIN","AMIODARONE","POSACONAZOLE","MICONAZOLE"
]

PATH_CONFIG = {
    # 模拟数据输出路径
    "simulated_data_dir": f"data/{path_name}/simulated_data",
    
    # 真实数据输入路径
    "raw_data_dir": f"data/{path_name}/raw",
    "poppk_data_dir": f"data/{path_name}/poppk_data",
    
    # 输出路径
    "finetune_dir": f"data/{path_name}/finetune_data",
    
    # 具体文件路径
    "input_files": {
        "feature_data": f"data/{path_name}/poppk_data/feature_data.csv",
        "pc_data": f"data/{path_name}/poppk_data/pc_data.csv",
        "feature_area": f"data/{path_name}/simulated_data/feature_area.xlsx",
    },
    
    "output_files": {
        "dose_cov": f"data/{path_name}/simulated_data/generate_dose_cov.csv",
        "pk_data": f"data/{path_name}/simulated_data/generate_PK.csv",
        "pop_data": f"data/{path_name}/simulated_data/generate_pop.csv",
        "dist_figures": f"data/{path_name}/simulated_data/dist_figures",
        "ske_data": f"data/{path_name}/simulated_data/generate_ske_data.csv",
        "ske_pk_cov": f"data/{path_name}/simulated_data/generate_ske_pk_cov.csv",
        "ske_train": f"data/{path_name}/simulated_data/generate_ske_train.csv",
        "ske_valid": f"data/{path_name}/simulated_data/generate_ske_valid.csv",
        "train_data": f"data/{path_name}/finetune_data/train_data_log.csv",
        "test_data": f"data/{path_name}/finetune_data/test_data_log.csv",
        "leaveone_dir": f"data/{path_name}/finetune_data/leaveone_log",
    }
}
