import pandas as pd
import numpy as np
import sklearn
import matplotlib.pyplot as plt
import sys
import logging
import warnings
warnings.filterwarnings('ignore')
from log_file import setup_logging
logger = setup_logging('yeojohnson_tech')
from scipy import stats

def vt(x_train_num,x_test_num):
    try:
       for i in x_train_num.columns:
         x_train_num[i+'_yeo'],alpha= stats.yeojohnson(x_train_num[i])
         x_test_num[i+'_yeo'],alpha= stats.yeojohnson(x_test_num[i])
         x_train_num=x_train_num.drop(i,axis=1)
         x_test_num=x_test_num.drop(i,axis=1)
       logger.info(f'{x_train_num.columns}')
       return x_train_num,x_test_num
    except Exception as e:
       er_ty, er_msg, er_line = sys.exc_info()
       logger.info(f'Error in line no : {er_line.tb_lineno}:due to {er_msg}')