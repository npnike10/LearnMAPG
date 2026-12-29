from .q_learner import QLearner
from .coma_learner import COMALearner
from .drreinforcer_learner import DrReinforceRLearner
from .lica_learner import LICALearner

from .qtran_learner import QLearner as QTranLearner
from .actor_critic_learner import ActorCriticLearner
from .actor_critic_pac_learner import PACActorCriticLearner
from .actor_critic_pac_dcg_learner import PACDCGLearner
from .maddpg_learner import MADDPGLearner
from .ppo_learner import PPOLearner
from .mappo_gt_learner import CollectedMAPPOLearner, DRMAPPOGTLearner
from .dae_mappo import DAEMAPPOLearner
from .dae_mappo_gt import DAEMAPPOGTLearner
from .drmappo_learner import DRMAPPOLearner
from .drmaa2c_gt_learner import DRMAA2CGTLearner
from .learnmaa2c_gt_learner import LearnMAA2CGTLearner


REGISTRY = {}
REGISTRY["q_learner"] = QLearner
REGISTRY["coma_learner"] = COMALearner
REGISTRY["drreinforcer_learner"] = DrReinforceRLearner
REGISTRY["lica_learner"] = LICALearner

REGISTRY["qtran_learner"] = QTranLearner
REGISTRY["actor_critic_learner"] = ActorCriticLearner
REGISTRY["maddpg_learner"] = MADDPGLearner
REGISTRY["ppo_learner"] = PPOLearner
REGISTRY["drmappo_gt"] = DRMAPPOGTLearner
REGISTRY["dae_mappo"] = DAEMAPPOLearner
REGISTRY["dae_mappo_gt"] = DAEMAPPOGTLearner
REGISTRY["collected_mappo_gt"] = CollectedMAPPOLearner
REGISTRY["pac_learner"] = PACActorCriticLearner
REGISTRY["pac_dcg_learner"] = PACDCGLearner
REGISTRY["drmappo_learner"] = DRMAPPOLearner
REGISTRY["drmaa2c_gt_learner"] = DRMAA2CGTLearner
REGISTRY["learnmaa2c_gt_learner"] = LearnMAA2CGTLearner
