import sys
# 更新为正确的habitat-lab安装路径
#sys.path.insert(0, "/mnt/data/kaiwen/code/navigation/habitat-lab/habitat-lab")
import habitat
import os
import argparse
import csv
from tqdm import tqdm
from config_utils import hm3d_config,mp3d_config
from mapping_utils.transform import habitat_camera_intrinsic
from mapper import Instruct_Mapper
from objnav_agent import HM3D_Objnav_Agent
from habitat.config import read_write
from omegaconf import OmegaConf
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ["MAGNUM_LOG"] = "quiet"
os.environ["HABITAT_SIM_LOG"] = "quiet"
def write_metrics(metrics,path):
    with open(path, mode="w", newline="") as csv_file:
        fieldnames = metrics[0].keys()
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics)

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_episodes",type=int,default=500)
    parser.add_argument("--mapper_resolution",type=float,default=0.05)
    parser.add_argument("--path_resolution",type=float,default=0.2)
    parser.add_argument("--path_scale",type=int,default=5)
    parser.add_argument("--dataset",type=str,default="hm3d",choices=["hm3d","mp3d"],help="Dataset to evaluate on")
    parser.add_argument("--stage",type=str,default="val",help="Dataset split (val, train, etc.)")
    return parser.parse_known_args()[0]

if __name__ == "__main__":
    args = get_args()
    
    # Select dataset config based on argument
    if args.dataset == "hm3d":
        habitat_config = hm3d_config(stage=args.stage, episodes=args.eval_episodes)
        output_file = f"objnav_{args.dataset}_{args.stage}.csv"
    elif args.dataset == "mp3d":
        habitat_config = mp3d_config(stage=args.stage, episodes=args.eval_episodes)
        output_file = f"objnav_{args.dataset}_{args.stage}.csv"
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")
    
    # 用OmegaConf.merge安全修改只读DictConfig
    # new_conf = OmegaConf.create({"habitat": {"dataset": {"scenes_dir": "/mnt/data/kaiwen/InstructNav/habitat-lab/data/scene_datasets/habitat-test-scenes"}}})
    # habitat_config = OmegaConf.merge(habitat_config, new_conf)
    habitat_env = habitat.Env(habitat_config)
    habitat_mapper = Instruct_Mapper(habitat_camera_intrinsic(habitat_config),
                                    pcd_resolution=args.mapper_resolution,
                                    grid_resolution=args.path_resolution,
                                    grid_size=args.path_scale)
    habitat_agent = HM3D_Objnav_Agent(habitat_env,habitat_mapper)
    evaluation_metrics = []
    
    print(f"Running evaluation on {args.dataset} dataset, {args.stage} split, {args.eval_episodes} episodes")
    
    for i in tqdm(range(args.eval_episodes)):
        habitat_agent.reset()
        habitat_agent.make_plan()
        while not habitat_env.episode_over and habitat_agent.episode_steps < 495:
            habitat_agent.step()
        habitat_agent.save_trajectory("./tmp/episode-%d/"%i)
        evaluation_metrics.append({'success':habitat_agent.metrics['success'],
                                'spl':habitat_agent.metrics['spl'],
                                'distance_to_goal':habitat_agent.metrics['distance_to_goal'],
                                'object_goal':habitat_agent.instruct_goal})
        write_metrics(evaluation_metrics, output_file)