import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from experiments.scp_experiment import SCP_Experiment
from configs.fastai_configs import conf_fastai_xresnet1d101
from configs.ncp_configs import conf_ltc_ncp, conf_cfc_ncp

_HERE        = os.path.dirname(os.path.abspath(__file__))        # code/experiments
_REPO        = os.path.abspath(os.path.join(_HERE, '..', '..'))  # 仓库根目录

# 末尾斜杠必须保留：SCP_Experiment 和 utils 都用字符串拼接路径
datafolder   = os.path.join(_REPO, 'data', 'ptbxl') + '/'
outputfolder = os.path.join(_REPO, 'code', 'output') + '/'

models = [
    conf_fastai_xresnet1d101,
    conf_ltc_ncp,
    conf_cfc_ncp,
]

e = SCP_Experiment(
    'exp_ncp_superdiagnostic',
    'superdiagnostic',
    datafolder,
    outputfolder,
    models,
)
e.prepare()
e.perform()
e.evaluate()