from dataclasses import dataclass, field
from typing import List


@dataclass
class CompareConfig:
    image_dir: str = "."
    out_dir: str = "diff_output"
    epoch_name: str = "epoch_20"
    tag: str = "ctrl_D"
    seeds: List[int] = None
    show_seeds: List[int] = None
    diff_limit: float = 0.15
    img_vmax: float = 0.75
    grid_cols: int = 8
    overview_size: int = 256
    label_a: str = "Prompt A"
    label_b: str = "Prompt B"