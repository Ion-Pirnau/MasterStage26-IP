
from utils.other_utilities import (
    converti_exr_a_png_16bit, 
    inspect_png, 
    optimize_caption_files,
    run_comparison
)

from utils.utils_method import get_full_path
from utils.constants import (
    HEIGHTMAPS_EXR_LOCATION, 
    HEIGHTMAPS_PNG_LOCATION, 
    PATH_DATASET_GENERATED,  
    PATH_CAPTIONS_VALIDATION, 
    PATH_DATASET_VALIDATION,
    PATH_CAPTIONS_IMG,
    PATH_RENDERS,
    PATH_FOLDER_SDXL
)
from utils.configUtils import CompareConfig

if __name__ == "__main__":

    cfg = CompareConfig(
        image_dir=PATH_RENDERS,
        out_dir=PATH_FOLDER_SDXL,
        epoch_name="epoch_20",
        tag="ctrl_D",
        seeds=[26],
        show_seeds=[26],
        diff_limit=0.15,
        img_vmax=0.75,
        label_a="Prompt A",
        label_b="Prompt B",
    )

    #optimize_caption_files(PATH_CAPTIONS_IMG, PATH_CAPTIONS_IMG)
    #converti_exr_a_png_16bit(cartella_sorgente=HEIGHTMAPS_EXR_LOCATION, cartella_destinazione=PATH_DATASET_GENERATED)
    #inspect_png(get_full_path(PATH_DATASET_GENERATED, "heightmap_0000.png"))
    run_comparison(cfg=cfg)