REGISTRY = {}

from .basic_controller import BasicMAC
from .mappo_gt_controller import GroundTruthMAPPOMAC
from .non_shared_controller import NonSharedMAC
from .maddpg_controller import MADDPGMAC

REGISTRY["basic_mac"] = BasicMAC
REGISTRY["non_shared_mac"] = NonSharedMAC
REGISTRY["maddpg_mac"] = MADDPGMAC
REGISTRY["mappo_gt_mac"] = GroundTruthMAPPOMAC
# This controller only records the policy, independent of the reward source.
REGISTRY["recorded_mappo_mac"] = GroundTruthMAPPOMAC
