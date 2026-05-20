import copy
import logging
import numpy as np
# import supersuit as ss
import os
from gym import spaces
import sys
# from ..UCMEC import MA_UCMEC_stat_coop
# from ..UCMEC_dyna import MA_UCMEC_dyna_coop
from ..UAV_MECbeam_hybrid import MA_UCMEC_stat_nocoop
from ..coopUAV_MEChybrid import MA_UCMEC_stat_coop
current_dir = os.getcwd()
mpe_path = os.path.join(current_dir, 'harl', 'envs', 'mpe')
sys.path.append(mpe_path)

logging.basicConfig()
logging.getLogger().setLevel(logging.ERROR)


class UCMECEnv:
    def __init__(self, args,action_space_type):
        self.action_space_type=action_space_type
        # algo_name = args.get("algo", {}).get("algorithm_name", "").lower()
        # if "mappo" in algo_name:
        #     print("mappo")
        #     self.env = MA_UCMEC_stat_coop(action_space_type, args)
        # else:
        # print("ippo")
        self.env =MA_UCMEC_stat_nocoop(action_space_type,args)
        # self.env =MA_UCMEC_dyna_coop(action_space_type,args)
        self.args = copy.deepcopy(args)
        # self.scenario = args["scenario"]
        # del self.args["scenario"]
        self.discrete = False
        if "max_cycles" in self.args:
            self.max_cycles = self.args["max_cycles"]
            self.args["max_cycles"] += 1
        else:
            self.max_cycles = 25
            self.args["max_cycles"] = 26
        self.cur_step = 0
        self.n_agents=self.env.agent_num
        self.agents = [f"agent_{i}" for i in range(self.n_agents)]
        state_space = self.env.state_space

        self.observation_space = self.env.observation_space
        self.action_spaces = self.env.action_space
        self.share_observation_space = self.repeat(state_space)
        # print("self.share_observation_space", self.share_observation_space)
        self.observation_space = self.unwrap(self.observation_space)
        self.action_space = self.unwrap(self.action_spaces)
        self._seed = 0

        # if true, action is a number 0...N, otherwise action is a one-hot N-dimensional vector
        # self.discrete_action_input = True
        self.discrete_action_input = False
        # print("self.env",self.env)
        self.env.reset()
        self.agents = [f"agent_{i}" for i in range(self.n_agents)]

    def step(self, actions,args):
        """
        return local_obs, global_state, rewards, dones, infos, available_actions
        """
        # print("self.action_space", actions)
        # print("self.wrap(actions.flatten()", self.wrap(actions.flatten()))
        if self.discrete:
            obs, rew, term, trunc, info,delay,rate,BOT,best_action = self.env.step(self.wrap(actions.flatten()),args)
        else:
            obs, rew, term, trunc, info,delay,rate,BOT,best_action,metrics= self.env.step(self.wrap(actions),args)
        # print("obs", obs)
        # print("rew", rew),metrics
        # print("term", term)
        # print("trunc", trunc)
        # print("info", info)
        self.cur_step += 1
        if self.cur_step == self.max_cycles:
            trunc = {agent: True for agent in self.agents}
            for agent in self.agents:
                info[agent]["bad_transition"] = True
        dones = {agent: term[agent] or trunc[agent] for agent in self.agents}
        # print("self.env.state()", self.env.state[-1])
        s_obs = self.repeat(self.env.state[-1])
        total_reward = sum([rew[agent] for agent in self.agents])
        rewards = [[total_reward]] * self.n_agents
        return (
            self.unwrap(obs),
            s_obs,
            rewards,
            self.unwrap(dones),
            self.unwrap(info),
            self.get_avail_actions(),delay,rate,BOT,best_action,metrics
        )

    def reset(self):
        """Returns initial observations and states"""
        self._seed += 1
        self.cur_step = 0
        obs = self.unwrap(self.env.reset(seed=self._seed))
        s_obs = self.repeat(self.env.state[-1])
        # state_shape = self.env.state[-1].shape 
        # s_obs = np.random.random(state_shape)
        # print("s_obs", s_obs, len(s_obs)) 
        return obs, s_obs, self.get_avail_actions()

    def get_avail_actions(self):
        if self.action_space_type == "discrete":
            avail_actions = []
            for agent_id in range(self.n_agents):
                avail_agent = self.get_avail_agent_actions(agent_id)
                avail_actions.append(avail_agent)
            return avail_actions
        else:
            return None

    def get_avail_agent_actions(self, agent_id):
        """Returns the available actions for agent_id"""
        return [1] * self.action_space[agent_id].n

    def render(self):
        self.env.render()

    def close(self):
        self.env.close()

    def seed(self, seed):
        self._seed = seed

    def wrap(self, l):
        d = {}
        for i, agent in enumerate(self.agents):
            d[agent] = l[i]
        return d

    def unwrap(self, d):
        l = []
        for agent in self.agents:
            l.append(d[agent])
        return l

    def repeat(self, a):
        return [a for _ in range(self.n_agents)]
