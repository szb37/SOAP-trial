import os

src = os.path.dirname(os.path.abspath(__file__))
codebase = os.path.abspath(os.path.join(src, os.pardir))
data = os.path.abspath(os.path.join(codebase, 'data'))
exports = os.path.abspath(os.path.join(codebase, 'exports'))
AEs = os.path.abspath(os.path.join(exports, 'AEs'))
indose = os.path.abspath(os.path.join(exports, 'in_dose'))
postdose = os.path.abspath(os.path.join(exports, 'post_dose'))
corrmats = os.path.abspath(os.path.join(exports, 'corr_mats'))
trajectories = os.path.abspath(os.path.join(exports, 'trt_trajectories'))
guesses = os.path.abspath(os.path.join(exports, 'trt_guess'))
crosstrial = os.path.abspath(os.path.join(exports, 'crosstrial'))
miscs = os.path.abspath(os.path.join(exports, 'miscs'))