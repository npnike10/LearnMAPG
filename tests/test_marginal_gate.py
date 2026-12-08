import torch
from learners.marginal_gate import episode_scores, window_decision
from learners.marginal_mappo_learned import exact_marginals


def test_state_reference_with_deterministic_and_masked_actions():
    probs=torch.tensor([[[0.,1.],[.25,.75]]])
    states=torch.tensor([[1.]])
    def prediction(s,a):
        return (a[...,0]+2*a[...,1]).float()
    m,b=exact_marginals(prediction,states,torch.tensor([[0,1]]),probs,2,return_baseline=True)
    torch.testing.assert_close(b,torch.tensor([2.5]))
    torch.testing.assert_close(m,torch.tensor([[1.5,3.]]))


def test_window_calibration_support_and_prediction_skill():
    valid=torch.ones(1000,3,1,dtype=torch.bool)
    valid[:,2]=False
    y=torch.tensor([0.,1.,999.]).reshape(1,3,1).expand(1000,-1,-1)
    b=torch.full_like(y,.5)
    def decide(m):
        scores=episode_scores(y,m,b,valid)
        return window_decision(scores,.25,20)[0]
    assert decide(y)
    assert not decide(b)
    assert not decide(2*y-.5)
    rare=y.clone()
    rare[10:]=b[10:]
    assert not decide(rare)


def test_vanilla_prefix_and_fork_checkpoint(tmp_path, monkeypatch):
    from components.episode_buffer import EpisodeBatch
    from controllers.mappo_gt_controller import GroundTruthMAPPOMAC
    from learners.gated_marginal_mappo import GatedMarginalMAPPOLearner
    from learners.ppo_learner import PPOLearner
    from test_learnmaa2c_gt import arguments, Logger, replay_scheme

    args=arguments(batch_size=2,buffer_size=2,seed=7,epochs=4,eps_clip=.05,
                   gate_phase='warmup',gate_tolerance=.25,gate_window_episodes=2,
                   gate_min_episodes=1,gate_required_windows=2,joint_batch_size=100,
                   lr_R=.00043,grad_norm_=1.,positive_reward_replay=True)
    scheme=replay_scheme(3)
    scheme.update(actions_onehot=dict(vshape=(3,),group='agents'),behavior_probs=dict(vshape=3,group='agents'))
    group={'agents':3}
    def make(cls):
        torch.manual_seed(47)
        return cls(GroundTruthMAPPOMAC(scheme,group,args),scheme,Logger(),args)
    vanilla=make(PPOLearner)
    gate=make(GatedMarginalMAPPOLearner)
    batch=EpisodeBatch(scheme,group,2,3)
    batch['filled'].fill_(1)
    batch['avail_actions'].fill_(1)
    batch['obs'].normal_()
    batch['state'].normal_()
    batch['reward'][:,0]=1
    monkeypatch.setattr('learners.gated_marginal_mappo.window_decision',lambda *x:(True,{}))
    for step in (4,8):
        vanilla.mac.init_hidden(2)
        for t in range(2):
            batch['behavior_probs'][:,t]=vanilla.mac.forward(batch,t).detach()
        vanilla.train(batch,step,0)
        gate.train(batch,step,0)
        for module in ('mac','critic','target_critic'):
            for a,b in zip(getattr(vanilla,module).parameters(),getattr(gate,module).parameters()):
                torch.testing.assert_close(a,b)
    assert gate.open_step==8 and gate.positive_replay.samples
    ckpt=tmp_path/'8';ckpt.mkdir()
    gate.save_models(ckpt)
    args.checkpoint_path=str(tmp_path)
    branches=[]
    for phase in ('vanilla','marginal'):
        args.gate_phase=phase
        restored=make(GatedMarginalMAPPOLearner)
        restored.load_models(ckpt)
        for a,b in zip(restored.target_critic.parameters(),gate.target_critic.parameters()):
            torch.testing.assert_close(a,b)
        branches.append(restored.prepare_agent_rewards(batch,batch['reward'][:,:-1].expand(-1,-1,3),
                                                       torch.ones(2,2,3),12))
    torch.testing.assert_close(branches[0],batch['reward'][:,:-1].expand(-1,-1,3))
    assert not torch.allclose(*branches)
