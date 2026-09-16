####################################
#   First Test:  Superdiagnostic tesk with original models from repository.
####################################



import os

from experiments.scp_experiment import SCP_Experiment
from configs.fastai_configs import conf_fastai_xresnet1d101

# 路径锚定到本文件位置，与启动目录无关。
# 末尾斜杠必须保留：SCP_Experiment 和 utils 都用字符串拼接路径。
_REPO        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
datafolder   = os.path.join(_REPO, 'data', 'ptbxl') + '/'
outputfolder = os.path.join(_REPO, 'code', 'output') + '/'

models = [conf_fastai_xresnet1d101]
e = SCP_Experiment('exp_superdiagnostic_test', 'superdiagnostic',
                    datafolder, outputfolder, models)
e.prepare()
e.perform()
e.evaluate()