import os
import sys

from .multiagentenv import MultiAgentEnv
from .gymma import GymmaWrapper
from .smaclite_wrapper import SMACliteWrapper
from .gym_multigrid_wrapper import GymMultiGridWrapper
from .n_step_matrix_game import register_n_step_matrix_game
from .stage_gate_mmdp import register_stage_gate_mmdp
# from .maee_wrapper import MAEEWrapper


if sys.platform == "linux":
    os.environ.setdefault(
        "SC2PATH", os.path.join(os.getcwd(), "3rdparty", "StarCraftII")
    )


def __check_and_prepare_smac_kwargs(kwargs):
    assert "common_reward" in kwargs and "reward_scalarisation" in kwargs
    assert kwargs[
        "common_reward"
    ], "SMAC only supports common reward. Please set `common_reward=True` or choose a different environment that supports general sum rewards."
    del kwargs["common_reward"]
    del kwargs["reward_scalarisation"]
    assert "map_name" in kwargs, "Please specify the map_name in the env_args"
    return kwargs


def smaclite_fn(**kwargs) -> MultiAgentEnv:
    kwargs = __check_and_prepare_smac_kwargs(kwargs)
    return SMACliteWrapper(**kwargs)


def gymma_fn(**kwargs) -> MultiAgentEnv:
    assert "common_reward" in kwargs and "reward_scalarisation" in kwargs
    return GymmaWrapper(**kwargs)


def pogema_fn(**kwargs) -> MultiAgentEnv:
    from .pogema_wrapper import PogemaWrapper

    return PogemaWrapper(**kwargs)


def jumanji_fn(**kwargs) -> MultiAgentEnv:
    from .jumanji_wrapper import JumanjiWrapper

    return JumanjiWrapper(**kwargs)


def smax_fn(**kwargs) -> MultiAgentEnv:
    from .smax_wrapper import SMAXWrapper

    return SMAXWrapper(**kwargs)


REGISTRY = {}
REGISTRY["smaclite"] = smaclite_fn
REGISTRY["gymma"] = gymma_fn
REGISTRY["pogema"] = pogema_fn
REGISTRY["jumanji"] = jumanji_fn
REGISTRY["smax"] = smax_fn


# registering both smac and smacv2 causes a pysc2 error
# --> dynamically register the needed env
def register_smac():
    from .smac_wrapper import SMACWrapper

    def smac_fn(**kwargs) -> MultiAgentEnv:
        kwargs = __check_and_prepare_smac_kwargs(kwargs)
        return SMACWrapper(**kwargs)

    REGISTRY["sc2"] = smac_fn


def register_smacv2():
    from .smacv2_wrapper import SMACv2Wrapper

    def smacv2_fn(**kwargs) -> MultiAgentEnv:
        kwargs = __check_and_prepare_smac_kwargs(kwargs)
        return SMACv2Wrapper(**kwargs)

    REGISTRY["sc2v2"] = smacv2_fn

def gym_multigrid_fn(**kwargs) -> MultiAgentEnv:
    return GymMultiGridWrapper(**kwargs)

REGISTRY["gym_multigrid"] = gym_multigrid_fn
register_n_step_matrix_game()
register_stage_gate_mmdp()

# def maee_fn(**kwargs) -> MultiAgentEnv:
#     return MAEEWrapper(**kwargs)

# REGISTRY["maee"] = maee_fn
