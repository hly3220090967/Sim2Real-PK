"""
伊布替尼(Ibrutinib)药物特定配置模块
迁移到其他药物时，修改此文件即可
"""


path_name = "dara"
TIME_SERIES_CONFIG = {
    "step": 1,                    # 时间步长(天)
    "time_max": 1000,                # 最大时间点(天)
    "pre_first_start": 50.0,        # 首次给药前起始"伪时间"
    "pre_first_cap": 80.0,          # 首次给药前"伪时间"上限
}

# Dara药物剂量配置：按体重计算，多梯度剂量选项以增强模型泛化能力
DOSE_CONFIG = {
    "dose_per_kg_options": [4, 6, 8, 10, 12, 14, 16, 18, 20],  # 每公斤体重的剂量选项(mg/kg)，覆盖4-20mg/kg范围
}

# Dara药物协变量配置：从feature_area.xlsx读取取值范围
COVARIATE_CONFIG = {
    "WEIGHT": {"source": "feature_area", "column": "WEIGHT"},  # 从feature_area.xlsx读取
    "ALB": {"source": "feature_area", "column": "ALB"},       # 从feature_area.xlsx读取
    "TPMM": {"values": [0, 1]},                                # 分类变量：0或1
    "SEX": {"values": [0, 1]},                                 # 分类变量：0或1
}

# =========================
# 2) population 侧：读取 + CYP3Ai（你给的逻辑）+ 类型清洗（先不对数值做终插补）
# =========================
# 你模型需要的列
population_columns = [ 
                        "WEIGHT","HEIGHT","AGE","SEX", "ASIAN", "BLACK", "WHITE", 
                      "ALT", "ALP", "AST", "LDH","BILI",  "CREAT", "URATE_S", "BUN", "ALB",
                       "CA", "GLUC_S", "CL", "K", "SODIUM", "MG","PHOS",	"BICARB",	
                      "NEUT","MONO","HGB", "PLAT", "LYM", "WBC",	
                      "DIABP","SYSBP", "TEMP", "PULSE",	
                      "IGG", "IGA", "IGM", "IGD", "IGE",
                      "MCPROT_S", "MPROTS_S", "PROT", "MPROTSPT_S","PROT_U",
                      "PLSCECE_BMA","KLCFR_S",	"LLCFR_S",	"KLCLLCFR_S",
                      "ASIAN", "BLACK", "WHITE", "OTHER_RACE",
                      "CFZDEX",	"KRD", "TPMM"]

# 二元药物列（0/1）
med_binary_cols = [
   "CFZDEX",	"KRD"
]

race_cols = ["ASIAN", "BLACK", "WHITE", "OTHER_RACE"]

# 数值实验室/体重列（后面用训练集中位数插补）
numeric_lab_cols = [
            "WEIGHT","HEIGHT","AGE","SEX", 
            "ALT", "ALP", "AST", "LDH","BILI",  "CREAT", "URATE_S", "BUN", "ALB",
            "CA", "GLUC_S", "CL", "K", "SODIUM", "MG","PHOS",	"BICARB",	
            "NEUT","MONO","HGB", "PLAT", "LYM", "WBC",	
            "DIABP","SYSBP", "TEMP", "PULSE",	
            "IGG", "IGA", "IGM", "IGD", "IGE",
            "MCPROT_S", "MPROTS_S", "PROT", "MPROTSPT_S","PROT_U",
            "PLSCECE_BMA","KLCFR_S",	"LLCFR_S",	"KLCLLCFR_S"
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
        "train_data": f"data/{path_name}/finetune_data/train_data.csv",
        "test_data": f"data/{path_name}/finetune_data/test_data.csv",
        "leaveone_dir": f"data/{path_name}/finetune_data/leaveone",
    }
}
