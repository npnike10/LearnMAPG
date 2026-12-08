from block_model import expectations,fit
from forest_learner import ForestMarginal
from learners.ppo_learner import PPOLearner
from pathlib import Path
import os
import torch

class BlockMarginal(ForestMarginal):
    asset_family="block"
    predict=staticmethod(expectations)

    def refit(self,x,u,y,w,seed):
        return fit(x,u,y,self.args.n_actions,seed,w)

    def load_models(self,path):
        path=Path(path)
        if (path/"overnight_reward.th").exists():
            return super().load_models(path)
        source=Path(os.environ["OVERNIGHT_ROOT"])/"inputs/capacity/3001377"
        if "_capacity3m_" not in self.args.name or path.resolve()!=source.resolve():
            raise ValueError("Unrecognized reward checkpoint")
        PPOLearner.load_models(self,path)
        device=self.args.device
        d=torch.load(path/"gate.th",map_location=device,weights_only=True)
        if d["open_step"] is not None:raise ValueError("Warm-up used learned marginal rewards")
        self.target_critic.load_state_dict(d["target"])
        self.critic_training_steps=d["steps"];self.last_target_update_step=d["last"]
        state=torch.load(path/"marginal_reward.th",map_location=device,weights_only=True)
        vars(self.rew_ms).update(state[2]["rew_ms"])
        assert self.agent_optimiser.param_groups[0]["lr"]==self.args.lr==.00023
        assert self.critic_optimiser.param_groups[0]["lr"]==.00023 and self.args.epochs==4 and self.args.eps_clip==.05
        for name,model in (("agent",self.mac.agent),("critic",self.critic)):
            saved=torch.load(path/(name+".th"),map_location=device,weights_only=True)
            for key,value in model.state_dict().items():torch.testing.assert_close(value,saved[key],rtol=0,atol=0)
        print("Restored warm-up actor, critic, target statistics and optimizer",path,self.critic_training_steps,flush=True)
