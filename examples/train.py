"""Train an algorithm."""
import argparse
import json
from harl.utils.configs_tools import get_defaults_yaml_args, update_args
    
    
def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--algo",
        type=str,
        default="hatrpo", 
        choices=[
            "happo",
            "hatrpo",
            "haa2c",
            "haddpg",
            "hatd3",
            "hasac", 
            "had3qn", 
            "maddpg",
            "mappo",
            "SEED",
        ],
        help="Algorithm name. Choose from: happo, hatrpo, haa2c, haddpg, hatd3, hasac, had3qn, maddpg, mappo.",
    )
    parser.add_argument(
        "--env",
        type=str,
        default="smac", # TODO: environment is changed here
        choices=[
            "smac",
            "mamujoco",
            "pettingzoo_mpe",
            "gym",
            "football",
            "dexhands",
            "smacv2",
            "lag",
        ],
        help="Environment name. Choose from: smac, mamujoco, pettingzoo_mpe, gym, football, dexhands, smacv2, lag.",
    )
    parser.add_argument(
        "--exp_name", type=str, default="result", help="Experiment name."
    )
    parser.add_argument(
        "--load_config",
        type=str,
        default="",
        help="If set, load existing experiment config file instead of reading from yaml config file.",
    )
    parser.add_argument(
        "--action_perturb",
        type=bool,
        default=False,
        help="If set, the reward is perturbed.",
    )
    parser.add_argument(
        "--reward_perturb",
        type=bool,
        default=False,
        help="If set, the reward is perturbed.",
    )
    parser.add_argument(
        "--reward_eps",
        type=float,
        default=0.5,
        help="The reward perturbation strength.",
    )
    parser.add_argument(
        "--action_eps",
        type=float,
        default=0.5,
        help="The action perturbation strength.",
    )
    parser.add_argument(
        "--seq_strategy",
        type=str,
        choices=[
            "random",
            "cyclic",
            "greedy",
            "semi_greedy",
            "greedy_r",
            "semi_greedy_r",
            "reverse_greedy",
            "reverse_semi_greedy",
        ],
        default="semi_greedy",
    )
    
    
    parser.add_argument(
        "--use_agent_block",
        # action="store_false",
        type=bool,
        default=True,
        help="update the agent blocks",
    )
    parser.add_argument(
        "--use_cum_sequence",
        # action="store_true",
        type=bool,
        default=True,
        help="update the agent blocks",
    )
    parser.add_argument(
        "--block_num",
        type=int,
        default=1,
        help="split the agents into `block_num` blocks when using shared policy",
    )
    
    
    args, unparsed_args = parser.parse_known_args()
    
    if args.reward_perturb:
        args.exp_name = 'reward_perturb'

    def process(arg):
        try:
            return eval(arg)
        except:
            return arg

    keys = [k[2:] for k in unparsed_args[0::2]]  # remove -- from argument
    values = [process(v) for v in unparsed_args[1::2]]
    unparsed_dict = {k: v for k, v in zip(keys, values)}
    args = vars(args)  # convert to dict
    if args["load_config"] != "":  # load config from existing config file
        with open(args["load_config"], encoding="utf-8") as file:
            all_config = json.load(file)
        args["algo"] = all_config["main_args"]["algo"]
        args["env"] = all_config["main_args"]["env"]
        algo_args = all_config["algo_args"]
        env_args = all_config["env_args"]
    else:  # load config from corresponding yaml file
        algo_args, env_args = get_defaults_yaml_args(args["algo"], args["env"])
    update_args(unparsed_dict, algo_args, env_args)  # update args from command line

    # if args["env"] == "dexhands":
    #     import isaacgym  # isaacgym has to be imported before PyTorch

    # note: isaac gym does not support multiple instances, thus cannot eval separately
    if args["env"] == "dexhands":
        algo_args["eval"]["use_eval"] = False
        algo_args["train"]["episode_length"] = env_args["hands_episode_length"]

    # start training
    from harl.runners import RUNNER_REGISTRY

    runner = RUNNER_REGISTRY[args["algo"]](args, algo_args, env_args)
    runner.run()
    runner.close()


if __name__ == "__main__":
    main()
