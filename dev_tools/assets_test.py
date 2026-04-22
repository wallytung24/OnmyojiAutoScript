import sys
import cv2
import numpy as np

from numpy import float32, int32, uint8, fromfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from module.logger import logger
from module.atom.image import RuleImage
from module.atom.ocr import RuleOcr


def load_image(file: str):
    file = Path(file)
    img = cv2.imdecode(fromfile(file, dtype=uint8), -1)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    height, width, channels = img.shape
    if height != 720 or width != 1280:
        logger.error(f'Image size is {height}x{width}, not 720x1280')
        return None
    return img


def detect_image(file: str, targe: RuleImage) -> bool:
    img = load_image(file)
    result = targe.test_match(img)
    logger.info(f'[{targe.name}]: {result}')
    return result


def detect_ocr(file: str, target: RuleOcr):
    img = load_image(file)
    return target.ocr(img)


def detect_ocr_debug(file: str, target: RuleOcr):
    """
    Like detect_ocr but logs the raw text from PaddleOCR before after_process strips it,
    so you can see exactly what the engine read.
    """
    img = load_image(file)
    if img is None:
        return

    cropped = target.crop(img, target.roi)
    logger.info(f'[{target.name}] Cropped shape: {cropped.shape}')

    raw_result, score = target.model.ocr_single_line(cropped)
    logger.info(f'[{target.name}] Raw OCR text : "{raw_result}" (score={score:.3f})')

    processed = target.after_process(raw_result)
    logger.info(f'[{target.name}] After process: "{processed}"')

    final = target.ocr(img)
    logger.info(f'[{target.name}] Final result : {final}')
    return final


# 图片文件路径 可以是相对路径
IMAGE_FILE = r"C:\Users\wally\Documents\MuMuSharedFolder\Screenshots\MuMu-20260408-231639-864.png"
if __name__ == '__main__':
    from tasks.RichMan.script_task import ScriptTask
    targe = ScriptTask.I_MALL_BONDLINGS_SURE
    print(detect_image(IMAGE_FILE, targe))

    # ocr debug demo — shows raw paddle output before cleanup
    from tasks.RealmRaid.assets import RealmRaidAssets
    detect_ocr_debug(IMAGE_FILE, RealmRaidAssets.O_NUMBER)

    # ocr demo
    # from tasks.KekkaiActivation.assets import KekkaiActivationAssets
    # target = KekkaiActivationAssets.O_CARD_ALL_TIME
    # print(detect_ocr(IMAGE_FILE, target))
