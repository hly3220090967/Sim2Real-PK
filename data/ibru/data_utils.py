#ibrutinib
population_columns = [ "meal", "CYP3Ai","CREAT", "BUN","K","ALT", "AST", "ALP", "BILI", "RBC", "HGB", "SODIUM", "CA",
                        "IGG", "IGA", "IGM", "GLUC", "LDH", "PLAT", "WBC", "WEIGHT",
                        "PIOGUTAZONE", "DEXAMETHASONE", "METHYLPREDNISOLONE", "PREDNISOLONE",
                        "PREDNISONE", "CICLOSPORIN", "KETOCONAZOLE", "VORICONAZOLE", "SIROLIMUS",
                        "TACROLIMUS", "DILTIAZEM", "FLUCONAZOLE",
                        "ERYTHROMYCIN", "AMIODARONE", "AMLODIPINE", "GABAPENTIN", "CIPROFLOXACIN",
                        "POSACONAZOLE", "MICONAZOLE", "RANITIDINE", "IMATINIB", "SEX"
                        ]
other_pop = ["CREAT", "BUN","K","ALT", "AST", "ALP", "BILI", "RBC", "HGB", "SODIUM", "CA",
                        "IGG", "IGA", "IGM", "GLUC", "LDH", "PLAT", "WBC", "WEIGHT",
                        "PIOGUTAZONE", "DEXAMETHASONE", "METHYLPREDNISOLONE", "PREDNISOLONE",
                        "PREDNISONE", "CICLOSPORIN", "KETOCONAZOLE", "VORICONAZOLE", "SIROLIMUS",
                        "TACROLIMUS", "DILTIAZEM", "FLUCONAZOLE",
                        "ERYTHROMYCIN", "AMIODARONE", "AMLODIPINE", "GABAPENTIN", "CIPROFLOXACIN",
                        "POSACONAZOLE", "MICONAZOLE", "RANITIDINE", "IMATINIB", "SEX", ]
# population_columns = ["meal", "CYP3Ai"]
action_columns = ["dose_time", "dose", "dose_cumu"]
# action_columns = ["dose"]
observation_columns = ["Cp"]

# dara
# population_columns = [ 
#                         "WEIGHT","SEX", "TPMM","ALB","HEIGHT","AGE","ASIAN", "BLACK", "WHITE", 
#                       "ALT", "ALP", "AST", "LDH","BILI",  "CREAT", "URATE_S", "BUN", 
#                        "CA", "CL", "K", "SODIUM", "MG","PHOS",	"BICARB",	
#                       "NEUT","MONO","HGB", "PLAT", "LYM", "WBC",	
#                       "DIABP","SYSBP", "TEMP", "PULSE",	
#                       "IGG", "IGA", "IGM", "IGD", "IGE",
#                       "MCPROT_S", "MPROTS_S", "PROT", "MPROTSPT_S","PROT_U",
#                       "PLSCECE_BMA","KLCFR_S",	"LLCFR_S",	"KLCLLCFR_S",
#                       "CFZDEX",	"KRD", 
#                       "ASIAN", "BLACK", "WHITE", "OTHER_RACE",
#                       "CFZDEX",	"KRD"]
# other_pop = ["HEIGHT","AGE","ASIAN", "BLACK", "WHITE", 
#                       "ALT", "ALP", "AST", "LDH","BILI",  "CREAT", "URATE_S", "BUN", 
#                        "CA", "CL", "K", "SODIUM", "MG","PHOS",	"BICARB",	
#                       "NEUT","MONO","HGB", "PLAT", "LYM", "WBC",	
#                       "DIABP","SYSBP", "TEMP", "PULSE",	
#                       "IGG", "IGA", "IGM", "IGD", "IGE",
#                       "MCPROT_S", "MPROTS_S", "PROT", "MPROTSPT_S","PROT_U",
#                       "PLSCECE_BMA","KLCFR_S",	"LLCFR_S",	"KLCLLCFR_S",
#                       "CFZDEX",	"KRD", 
#                       "ASIAN", "BLACK", "WHITE", "OTHER_RACE",
#                       "CFZDEX",	"KRD"]
# action_columns = ["dose_time", "dose", "dose_cumu","duration"]
# observation_columns = ["Cp"]
