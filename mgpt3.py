import re
import time
import torch
import argparse
import numpy as np
import moviepy as mp
from pathlib import Path
import pytorch_lightning as pl
from omegaconf import OmegaConf

from motGPT.data.build_data import build_data
from motGPT.models.build_model import build_model
import motGPT.render.matplot.plot_3d_global as plot_3d
from motGPT.utils.motion_utils import postprocess_to_link_poses
from motGPT.config import get_module_config, resume_config


def render_motion(data, feats, output_dir, input_text):
    out_feats = postprocess_to_link_poses(torch.from_numpy(feats).float())
    fname = (
        time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime(time.time()))
        + "-"
        + re.sub("[^0-9a-zA-Z]+", "_", input_text.strip("."))
    )
    np.save(Path(output_dir) / (fname + ".npy"), out_feats)
    print(f"Saved output motion to: {Path(output_dir) / (fname + '.npy')}")

    if len(data.shape) == 3:
        data = data[None]
    if isinstance(data, torch.Tensor):
        data = data.cpu().numpy()

    output_gif_path = Path(output_dir) / (fname + ".gif")
    plot_3d.draw_to_batch(data, [input_text], [output_gif_path])
    print(f"Saved output motion gif to: {output_gif_path}")
    out_video = mp.VideoFileClip(output_gif_path)
    out_video.write_videofile(output_gif_path.with_suffix(".mp4"), logger=None)
    print(f"Saved output motion video to: {output_gif_path.with_suffix('.mp4')}")


def parse_args():
    """
    Parse arguments and load config files
    (adapted from motGPT/config.py)
    """
    parser = argparse.ArgumentParser(
        description="motGPT3 text-to-motion generation app"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=False,
        help="input text prompt",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        required=False,
        help="path to input text file",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=False,
        help="path to save output motion",
    )
    group = parser.add_argument_group("Training options")
    group.add_argument(
        "--cfg_assets",
        type=str,
        required=False,
        default="./configs/assets.yaml",
        help="config file for asset paths",
    )
    group.add_argument(
        "--cfg",
        type=str,
        required=False,
        default="./configs/webui.yaml",
        help="config file",
    )
    params = parser.parse_args()
    # Load yaml config files
    OmegaConf.register_new_resolver("eval", eval)
    cfg_assets = OmegaConf.load(params.cfg_assets)
    cfg_base = OmegaConf.load(Path(cfg_assets.CONFIG_FOLDER) / "default.yaml")
    cfg_exp = OmegaConf.merge(cfg_base, OmegaConf.load(params.cfg))
    if not cfg_exp.FULL_CONFIG:
        cfg_exp = get_module_config(cfg_exp, cfg_assets.CONFIG_FOLDER)
    cfg = OmegaConf.merge(cfg_exp, cfg_assets)

    return params, cfg


if __name__ == "__main__":

    args, cfg = parse_args()

    # Check input
    if args.input is None and args.input_file is None:
        raise ValueError("Either --input or --input_file must be provided.")
    elif args.input is not None and args.input_file is not None:
        raise ValueError("Only one of --input or --input_file should be provided.")
    elif args.input_file is not None:
        with open(args.input_file, "r") as f:
            inputs = f.read().strip().split("\n")
    else:
        inputs = [args.input.strip()]

    # Check output path
    if args.output_path is None:
        output_path = Path(__file__).parent / "cache"
        output_path.mkdir(parents=True, exist_ok=True)
        print(f"No output path provided. Using default path: {output_path}")
    else:
        output_path = Path(args.output_path)
        output_path.mkdir(parents=True, exist_ok=True)
    print(args)

    # Load model
    pl.seed_everything(cfg.SEED_VALUE)
    device = torch.device("cuda") if cfg.ACCELERATOR == "gpu" else torch.device("cpu")
    datamodule = build_data(cfg, phase="test")
    model = build_model(cfg, datamodule).eval()
    state_dict = torch.load(cfg.TEST.CHECKPOINTS, map_location="cpu")["state_dict"]
    model.load_state_dict(state_dict)
    model.to(device)

    # Run inference and render output
    for input_text in inputs:
        prompt = model.lm.placeholder_fulfill(
            input_text, 0, model.lm.input_motion_holder_seq, ""
        )
        batch = {
            "length": [0],
            "text": [prompt],
            "motion_tokens_input": None,
            "feats_ref": None,
        }
        outputs = model(batch, task="t2m")
        out_feats = outputs["feats"][0]
        out_lengths = outputs["length"][0]
        out_joints = outputs["joints"][:out_lengths].detach().cpu().numpy()
        print("\n" + "_" * 100 + f'\nInput text: "{input_text}"\n')
        render_motion(out_joints, out_feats.to("cpu").numpy(), output_path, input_text)
        print("_" * 100)
