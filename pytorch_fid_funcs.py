"""مولّد تلقائياً — مكتبة pytorch_fid لـ APL.

مكتبة pytorch_fid للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية pytorch_fid، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

PYTORCH_FID_FUNCS = {
    "بيتورتش_فيد_فيد_سكور_جلب_اكتيفاتيونس": "pytorch_fid.fid_score.get_activations",
    "بيتورتش_فيد_فيد_سكور_ساف_فيد_إحصاءات": "pytorch_fid.fid_score.save_fid_stats",
    "بيتورتش_فيد_فيد_سكور_كالكولات_اكتيفاتيون_إحصاءات": "pytorch_fid.fid_score.calculate_activation_statistics",
    "بيتورتش_فيد_فيد_سكور_كالكولات_فريتشيت_ديستانك": "pytorch_fid.fid_score.calculate_frechet_distance",
    "بيتورتش_فيد_فيد_سكور_كالكولات_فيد_جيفين_باثس": "pytorch_fid.fid_score.calculate_fid_given_paths",
    "بيتورتش_فيد_فيد_سكور_كومبوت_إحصاءات_من_مسار": "pytorch_fid.fid_score.compute_statistics_of_path",
    "بيتورتش_فيد_فيد_سكور_مين": "pytorch_fid.fid_score.main",
    "بيتورتش_فيد_فيد_سكور_يماج_مسار_داتاسيت": "pytorch_fid.fid_score.ImagePathDataset",
    "بيتورتش_فيد_ينسيبتيون_FID_ينسيبتيون_A": "pytorch_fid.inception.FIDInceptionA",
    "بيتورتش_فيد_ينسيبتيون_FID_ينسيبتيون_A_فوروارد": "pytorch_fid.inception.FIDInceptionA.forward",
    "بيتورتش_فيد_ينسيبتيون_FID_ينسيبتيون_C": "pytorch_fid.inception.FIDInceptionC",
    "بيتورتش_فيد_ينسيبتيون_FID_ينسيبتيون_C_فوروارد": "pytorch_fid.inception.FIDInceptionC.forward",
    "بيتورتش_فيد_ينسيبتيون_FID_ينسيبتيون_E_1": "pytorch_fid.inception.FIDInceptionE_1",
    "بيتورتش_فيد_ينسيبتيون_FID_ينسيبتيون_E_1_فوروارد": "pytorch_fid.inception.FIDInceptionE_1.forward",
    "بيتورتش_فيد_ينسيبتيون_FID_ينسيبتيون_E_2": "pytorch_fid.inception.FIDInceptionE_2",
    "بيتورتش_فيد_ينسيبتيون_FID_ينسيبتيون_E_2_فوروارد": "pytorch_fid.inception.FIDInceptionE_2.forward",
    "بيتورتش_فيد_ينسيبتيون_فيد_ينسيبتيون_ف_3": "pytorch_fid.inception.fid_inception_v3",
    "بيتورتش_فيد_ينسيبتيون_ينسيبتيون_V_3": "pytorch_fid.inception.InceptionV3",
    "بيتورتش_فيد_ينسيبتيون_ينسيبتيون_V_3_فوروارد": "pytorch_fid.inception.InceptionV3.forward",
}

PYTORCH_FID_CONSTS = {
    "بيتورتش_فيد_ينسيبتيون_FID_ويغتس_URL": "pytorch_fid.inception.FID_WEIGHTS_URL",
    "بيتورتش_فيد_ينسيبتيون_ينسيبتيون_V_3_افتراضي_BLOCK_INDEX": "pytorch_fid.inception.InceptionV3.DEFAULT_BLOCK_INDEX",
}

IMPORT_MODULES = ['pytorch_fid', 'pytorch_fid.fid_score', 'pytorch_fid.inception']
IMPORT_CHECK = r"(?<![\w.])(?:pytorch_fid)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

PYTORCH_FID_HELP = [
    "# pytorch_fid - مكتبة pytorch_fid للغة APL",
]

_PYTORCH_FID_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _pytorch_fid_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in PYTORCH_FID_CONSTS:
        return PYTORCH_FID_CONSTS[word]
    if word in PYTORCH_FID_FUNCS:
        return PYTORCH_FID_FUNCS[word] + (open_paren or "")
    return match.group(0)


def PYTORCH_FID_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _PYTORCH_FID_TOKEN.sub(_pytorch_fid_replace, text)
