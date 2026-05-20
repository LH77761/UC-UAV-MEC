import gym
from gym import spaces
from gym.utils import seeding
import numpy as np
import math
import cvxpy as cp
from harl.envs.utils.order import *

class MA_UCMEC_stat_nocoop(object):
    def __init__(self,action_space_type,args,render:bool=False):
        self.args=args
        self.numap=args["ap"]
        self.cluster_size=args["cluster"]
        self.pmax= args["pmax"]
        self.u=args["users"]
        self.scale=args["scale"]
        self.total_delay_list=[]
        self.uplink_rate_list=[]
        self.is_mobile=False
        gym.logger.set_level(40)
        np.random.seed(3)
        self.varsig = 16  # Number of antennas per AP
        self.K = 3  # Number of MEC CPUs
        #exppmax
        self.P_max = self.pmax  # Maximum user/pilot transmit power
        self.M = 30
        self.N = 60
        #expusers
        self.M_sim = self.u
        #expaps
        self.N_sim = self.numap
        #expedge
        self.C_edge = np.random.uniform(10e9, 20e9, [self.K, 1])  # MEC CPU capacity in Hz
        self.locations_users = np.random.uniform(0, 900, [self.M, 3])
        self.locations_users[:, 2] = 0  # Ground users

        self.locations_aps = np.random.uniform(0, 900, [self.N, 3])
        self.locations_aps[:, 2] = np.random.uniform(100, 150, self.N)  # UAV-AP altitude

        self.locations_cpu = np.zeros([3, 3])
        self.locations_cpu[0] = [300, 300, 30]  # MEC platform
        self.locations_cpu[1] = [600, 300, 30]
        self.locations_cpu[2] = [450, 600, 30]

        # UE-to-UAV distances
        self.distance_matrix=np.zeros([self.M, self.N])
        self.distance_matrix_front = np.zeros([self.N, self.K])
        self.horizontal_dist_matrix = np.zeros([self.M, self.N])
        for i in range(self.M):
            for j in range(self.N):
                dx = self.locations_users[i, 0] - self.locations_aps[j, 0]
                dy = self.locations_users[i, 1] - self.locations_aps[j, 1]
                dz = self.locations_users[i, 2] - self.locations_aps[j, 2]
                horizontal_dist = math.sqrt(dx**2 + dy**2)
                self.horizontal_dist_matrix[i, j] = horizontal_dist
                self.distance_matrix[i, j] = math.sqrt(horizontal_dist**2 + dz**2)
        # UAV-to-CPU distances
        for i in range(self.N):
            for j in range(self.K):
                dx = self.locations_aps[i, 0] - self.locations_cpu[j, 0]
                dy = self.locations_aps[i, 1] - self.locations_cpu[j, 1]
                dz = self.locations_aps[i, 2] - self.locations_cpu[j, 2]
                self.distance_matrix_front[i, j] = math.sqrt(dx**2 + dy**2 + dz**2)
        self.C_user = np.random.uniform(2e8, 5e8, [1, self.M])  # UE CPU capacity in Hz
        self.Task_size = np.random.uniform(50000, 100000, [1, self.M])  # Task size in bits
        self.Total_bits = np.sum(self.Task_size[0, :self.M_sim])  # Total task size in bits
        self.Task_density = np.random.uniform(500, 1000, [1, self.M])  # CPU cycles per bit

        # Access channel
        self.tau_c = 0.1  # Coherence interval in seconds
        self.access_chan = np.zeros([self.M, self.N, self.varsig], dtype=complex) 
        self.B_G = 5e6  # G2A bandwidth
        self.f_carrier = 2e9  # Carrier frequency
        self.c = 3e8  # Speed of light
        # self.N_G = 10**(-100/10) / 1000  # Thermal noise power
        self.N_G = 1.380649e-23 * 290 * self.B_G  # N0 = kTB 
        self.a = 9.61  # Environment parameter
        self.b = 0.20  # Environment parameter
        self.eta_LoS = 12  # Excess LoS path loss in dB
        self.eta_NLoS = 28  # Excess NLoS path loss in dB
        self.PL = np.zeros([self.M, self.N])  # Path loss in dB
        self.beta = np.zeros([self.M, self.N])  # Large-scale fading
        self.gamma = np.zeros([self.M, self.N])  # Small-scale fading
        self.h = np.zeros([self.M, self.N, self.varsig], dtype=complex)  # Small-scale fading
        self.P_LoS = np.zeros([self.M, self.N])  # LoS probability
        self.P_NLoS = np.zeros([self.M, self.N])  # NLoS probability
        self.PL_LoS = np.zeros([self.M, self.N])  # LoS path loss in dB
        self.PL_NLoS = np.zeros([self.M, self.N])  # NLoS path loss in dB
        self.PL_avg = np.zeros([self.M, self.N])  # Average path loss in dB
        self.noise_access = 1.380649e-23 * 290 * self.B_G  # Access-link noise power
        
        # Path-loss model
        for i in range(self.M):
            for j in range(self.N):
                d = self.distance_matrix[i, j]
                horizontal_dist = self.horizontal_dist_matrix[i, j]
                z_n = self.locations_aps[j, 2]
                if horizontal_dist > 0:
                    theta = np.arctan(z_n / horizontal_dist)
                else:
                    theta = np.pi / 2  # Vertical link
                theta_deg = theta * 180 / np.pi
                self.P_LoS[i, j] = 1 / (1 + self.a * np.exp(-self.b * (theta_deg - self.a)))# LoS probability
                self.P_NLoS[i, j] = 1 - self.P_LoS[i, j]# NLoS probability
                L_mn = 20 * np.log10(4 * np.pi * self.f_carrier * d / self.c)# Free-space path loss
                self.PL_LoS[i, j] = L_mn + self.eta_LoS # LoS path loss
                self.PL_NLoS[i, j] = L_mn + self.eta_NLoS# NLoS path loss
                # Log-normal shadowing
                shadow_fading_dB = np.random.normal(0, 6)  # Shadowing in dB
                # Add shadowing in dB
                PL_LoS_total_dB = self.PL_LoS[i, j] + shadow_fading_dB
                PL_NLoS_total_dB = self.PL_NLoS[i, j] + shadow_fading_dB
                # Convert to linear gain
                PL_LoS_linear = 10 ** (-PL_LoS_total_dB / 10)
                PL_NLoS_linear = 10 ** (-PL_NLoS_total_dB / 10)
                # Average linear gain
                PL_avg_linear = (PL_LoS_linear * self.P_LoS[i, j] + PL_NLoS_linear * self.P_NLoS[i, j])
                PL_avg_linear = max(PL_avg_linear, 1e-10)  # Numerical floor
                # Store path loss and large-scale gain
                self.PL_avg[i, j] = -10 * np.log10(PL_avg_linear)
                self.beta[i, j] = PL_avg_linear
                for k in range(self.varsig):
                    # Rayleigh fading: h_{m,n} ~ CN(0, I_rho)
                    h_real = np.random.normal(0, 1 / np.sqrt(2))
                    h_imag = np.random.normal(0, 1 / np.sqrt(2))
                    self.h[i, j, k] = h_real + 1j * h_imag
                    self.access_chan[i, j, k] = np.sqrt(self.beta[i, j]) * self.h[i, j, k]
        # Fronthaul link
        self.bandwidth_f = 2e9  # Fronthaul bandwidth
        self.epsilon = 6e-4  # Blockage density
        self.p_ap = 1  # AP transmit power
        self.alpha_los = 3.2  # LoS path-loss exponent
        self.alpha_nlos = 4.5  # NLoS path-loss exponent
        self.psi_los = 3  # LoS Nakagami parameter
        self.psi_nlos = 2  # NLoS Nakagami parameter
        self.noise_front = 1.380649e-23 * 290 * self.bandwidth_f  # Fronthaul noise power

        self.G = np.zeros([self.N, self.K])  # Random antenna gain
        self.fai = math.pi / 6  # Main-lobe beamwidth
        self.Gm = 63.1  # Main-lobe gain
        self.Gs = 0.631  # Side-lobe gain
        self.Gain = np.array([self.Gm*self.Gm, self.Gm*self.Gs, self.Gs*self.Gs])
        self.Gain_pro = np.array(
            [(self.fai / (2 * math.pi)) ** 2,
            2 * self.fai * (2 * math.pi - self.fai) / (2 * math.pi) ** 2,
            ((2 * math.pi - self.fai) / (2 * math.pi)) ** 2])

        self.P_los = np.zeros([self.N, self.K])  # LoS probability
        self.link_type = np.zeros([self.N, self.K])  # Fronthaul link type
        for i in range(self.N):
            for j in range(self.K):
                self.P_los[i, j] = np.exp(-self.epsilon * self.distance_matrix_front[i, j] / 1000)
                self.link_type[i, j] = np.random.choice([0, 1], p=[self.P_los[i, j],1 - self.P_los[i, j]])  # 0 for LOS, 1 for NLOS
                self.G[i, j] = np.random.choice(self.Gain, p=self.Gain_pro.ravel())  # AP-to-CPU gain
                
        # print("Average LoS probability (AP-to-CPU):", np.mean(self.P_LoS_front))
        # Environment initialization
        self.n_agents=self.M_sim
        self.agent_num=self.n_agents
        self.agents = [f"agent_{i}" for i in range(self.n_agents)]
        self.obs_dim = 3  # Observation dimension per agent
        self._render = render
        self.obs_low = np.array([0, 0, 0])
        self.obs_high = np.array([2, self.P_max, 0.2])
        self.observation_space = spaces.Dict({
            f'agent_{agent_id}': spaces.Box(low=self.obs_low, high=self.obs_high, dtype=np.float32)
            for agent_id in range(self.n_agents)
        })
        self.action_space_type=action_space_type                                           
        if self.action_space_type == "hybrid":
            # Hybrid action: CPU selection and transmit-power ratio.
            self.action_space = {
                f'agent_{i}': spaces.Tuple((
                    spaces.Discrete(4),
                    spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
                ))
                for i in range(self.agent_num)
            }
        elif self.action_space_type == "discrete":
            self.action_space = {
                f'agent_{i}': spaces.Discrete(10)
                for i in range(self.agent_num)
            }
        elif self.action_space_type == "continuous":
            self.action_space = {
                f'agent_{i}': spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32)
                for i in range(self.agent_num)
            }
        else:
            raise ValueError(f"Unsupported action space type: {self.action_space_type}")
        
        self.uplink_rate_access_b = np.zeros([self.M_sim, 1])
        self.step_num = 0
        self.omega_last = np.zeros([self.M_sim])
        self.p_last = np.zeros([self.M_sim])
        self.delay_last = np.zeros([self.M_sim, 1])
        self.state=[]
        state=[]
        obs=[(0,0,0) for _ in range(self.n_agents)]
        for i in range(self.n_agents):#2*3
            obs[i] = np.random.uniform(low=self.obs_low, high=self.obs_high, size=(self.obs_dim,))
            state.append(obs[i]) 
            # Concatenate the observations of all agents into a single state vector
        state_vector = np.concatenate(state).flatten()  # Shape will be (9,)
            # Store the resulting state in self.state for each step
        self.state.append(state_vector)
        self.state_space = spaces.Box(low=np.tile(self.obs_low, (self.agent_num, 1)).flatten(), high=np.tile(self.obs_high, (self.agent_num, 1)).flatten(), shape=(self.agent_num*self.obs_dim,), dtype=np.float32)
        self.tau_c_user = (self.tau_c * np.random.uniform(0.8, 1.2, size=(self.M_sim,))).astype(np.float32)
        self.rho = int(self.varsig)       # Antennas per AP
        self.tau_p = self.M_sim  
        self.build_pilots_and_mmse()      # Build pilot matrix and MMSE variance
        self.cluster_matrix = self.cluster()
        # ==== Energy-related params (added) ====
        self.kappa_proc = 1e-28     # CMOS energy coefficient
        self.dt = float(self.tau_c) # Slot duration
        self.p_hover = 200.0        # UAV hovering power for diagnostics
        self.include_hover_in_reward = False  # Hovering is excluded from reward
                # Energy-constraint configuration
        cons_cfg = self.args.get("constraints", {})
        # Per-step average energy budget per user
        self.energy_budget = float(cons_cfg.get("energy_budget_J_per_user_step", 0.035))
        # Dual step size
        self.lambda_lr = float(cons_cfg.get("lambda_lr", 0.02))
        self.lambda_max    = getattr(self, "lambda_max", 3.0)
        # Multiplier initialization
        self.lambda_energy = float(cons_cfg.get("lambda_init", 0.0))
        self.lambda_energy = min(self.lambda_energy, 3.0)
        # EMA smoothing for episode energy
        self.ema_beta = float(cons_cfg.get("ema_beta", 0.9))
        self.energy_ema = float(cons_cfg.get("ema_init", self.energy_budget))

        # Episode-level accumulators
        self._ep_energy_sum = 0.0     # Accumulated average energy
        self._ep_energy_cnt = 0       # Number of valid steps

    def _resolve_algo_name(self):
        """Normalize algorithm name across string and nested-config call sites."""
        algo = self.args.get("algo", "")
        if isinstance(algo, str):
            return algo.lower()
        if isinstance(algo, dict):
            for key in ("algorithm_name", "algo"):
                value = algo.get(key, "")
                if isinstance(value, str) and value:
                    return value.lower()
        fallback = self.args.get("algorithm_name", "")
        return fallback.lower() if isinstance(fallback, str) else ""

    def build_pilots_and_mmse(self, pp_vec=None):
        # Orthogonal pilots
        self.tau_p = max(int(self.M_sim), int(self.tau_p))  # Ensure tau_p >= M_sim
        self.pilot_matrix = np.zeros((self.M_sim, self.tau_p), dtype=float)
        for m in range(self.M_sim):
            self.pilot_matrix[m, m] = 1.0  # Unit pilot sequence

        # Pilot power
        if pp_vec is None:
            pp_vec = np.full(self.M_sim, self.P_max, dtype=float)  # Default pilot power
        else:
            pp_vec = np.asarray(pp_vec, dtype=float).reshape(-1)

        # MMSE variance theta_{m,n}
        self.theta = np.zeros((self.M_sim, self.N_sim), dtype=float)
        for m in range(self.M_sim):
            for n in range(self.N_sim):
                num = self.tau_p * pp_vec[m] * (self.beta[m, n] ** 2)
                den = self.tau_p * pp_vec[m] * self.beta[m, n] + self.noise_access
                self.theta[m, n] = num / (den + 1e-30)

    def continuous_to_discrete(self, action):
        action = np.clip(action, 0.0, 0.999999)  # Keep action in range
        interval = 0.25
        discrete_action = int(action / interval)
        if discrete_action == 0:  # Local computing
            return 0, 0.0
        else:
            local_start = discrete_action * interval
            local_ratio = (action - local_start) / interval
            local_ratio = np.clip(local_ratio, 0.0, 1.0)
            power_ratio = 0.2 + 0.8 * local_ratio  
            return discrete_action, power_ratio


    def action_mapping(self, action_agent):
        if self.action_space_type == "continuous":
            discrete_action,power_ratio=self.continuous_to_discrete(action_agent)
            return discrete_action,power_ratio
        elif self.action_space_type == "discrete":
            if action_agent == 0:
                omega_agent = 0
                p_agent = 0
            else:
                omega_agent = (action_agent - 1) // 3 + 1
                p_agent = (action_agent - 1) % 3 + 1
            return omega_agent, p_agent
        else:
            discrete_part = action_agent[0]
            continuous_part = action_agent[1]
            if discrete_part == 0:
                omega_agent = 0
                p_agent = 0
            else:
                omega_agent = discrete_part  # CPU index 1--3
                if isinstance(continuous_part, (list, np.ndarray)):
                    p_agent = continuous_part[0]
                else:
                    p_agent =  continuous_part
            return omega_agent, p_agent

    def cluster(self):
        M, N = self.M_sim, self.N_sim
        Xi = int(self.cluster_size)
        Xi = max(1, min(Xi, N))  
        scores = np.asarray(self.theta[:M, :N], dtype=float)
        scores = np.nan_to_num(scores, nan=-np.inf, posinf=np.finfo(float).max, neginf=-np.inf)
        cluster_matrix = np.zeros((M, N), dtype=int)
        if Xi == N:
            top_idx = np.tile(np.arange(N), (M, 1))
        else:
            top_idx_unsorted = np.argpartition(scores, kth=N - Xi, axis=1)[:, -Xi:]
            row_indices = np.arange(M)[:, None]
            top_scores = scores[row_indices, top_idx_unsorted]
            order_in_top = np.argsort(-top_scores, axis=1)  # Descending order
            top_idx = top_idx_unsorted[row_indices, order_in_top]

        row_indices = np.arange(M)[:, None]
        cluster_matrix[row_indices, top_idx] = 1

        return cluster_matrix

        
    def compute_bot(self, total_delay):
        """
        Bits-on-time ratio with heterogeneous deadlines.
        """
        on_time = (total_delay[:, 0] <= self.tau_c_user).astype(float)  # shape (M_sim,)
        bits_on_time = np.sum(self.Task_size[0, :self.M_sim] * on_time)
        BOT = float(bits_on_time / self.Total_bits)
        return BOT
    
    def uplink_rate_cal(self, p, omega, return_zeta=False):
        """
        Uplink rate based on the access-link SINR expression.
        """
        M, N = self.M_sim, self.N_sim
        p = np.asarray(p, dtype=float).reshape(-1)
        omega = np.asarray(omega, dtype=float).reshape(-1)

        # Cluster set Phi_m and sum theta
        Phi = [np.where(self.cluster_matrix[m, :N] == 1)[0] for m in range(M)]
        sum_theta = np.array([
            float(np.sum(self.theta[m, phi])) if phi.size > 0 else 0.0
            for m, phi in enumerate(Phi)
        ])

        # Active offloading users with nonempty clusters
        active = (omega != 0) & (sum_theta > 0)

        rate = np.zeros((M, 1), dtype=float)
        zeta = np.zeros((M, 1), dtype=float)
        rho = float(self.rho)
        sigma_a2 = float(self.noise_access)

        for m in range(M):
            if not active[m]:
                continue
            # Signal term
            s_th = sum_theta[m]
            signal = p[m] * rho * (s_th ** 2)  # ρ * p_m * (Σϑ)^2

            # Interference projected onto target cluster Phi_m
            interference = 0.0
            phi_m = Phi[m]
            for i in range(M):
                if i == m or not active[i]:
                    continue
                interference += p[i] * float(np.sum(self.theta[i, phi_m] * self.beta[i, phi_m]))

            # Noise term
            noise = sigma_a2 * s_th

            z = signal / (interference + noise + 1e-30)
            zeta[m, 0] = z
            rate[m, 0] = self.B_G * np.log2(1.0 + z)

        return (rate, zeta) if return_zeta else rate



    def front_rate_cal(self, omega):
        """
        Compute per-link fronthaul rates and map them to user clusters.
        """
        N, K, M = self.N_sim, self.K, self.M_sim
        # Active AP-to-CPU links
        chi = np.zeros((N, K), dtype=int)
        user_cpu = np.full(M, -1, dtype=int)
        for m in range(M):
            if omega[m] == 0:
                continue
            k = int(omega[m] - 1)
            user_cpu[m] = k
            ap_idx = np.where(self.cluster_matrix[m, :] == 1)[0]
            chi[ap_idx, k] = 1

        # Per-link received power
        P_nk = np.zeros((N, K), dtype=float)
        for n in range(N):
            for k in range(K):
                if chi[n, k] == 0:
                    continue
                d = float(self.distance_matrix_front[n, k])
                alpha = self.alpha_los if self.link_type[n, k] == 0 else self.alpha_nlos
                path_gain = (max(d, 1.0) ** (-alpha))
                P_nk[n, k] = self.p_ap * self.G[n, k] * path_gain

        # Per-link fronthaul SINR
        r_fnk = np.zeros((N, K), dtype=float)
        for k in range(K):
            # Active links at this CPU
            active_n = np.where(chi[:, k] == 1)[0]
            if active_n.size == 0:
                continue
            total_pow_k = float(np.sum(P_nk[active_n, k]))
            for n in active_n:
                signal = P_nk[n, k]
                interf = max(total_pow_k - signal, 0.0)
                sinr_fk = signal / (interf + self.noise_front)
                r_fnk[n, k] = self.bandwidth_f * np.log2(1.0 + sinr_fk)

        # Map per-link rates back to user-AP entries
        front_rate_user = np.zeros((M, N), dtype=float)
        for m in range(M):
            k = user_cpu[m]
            if k < 0:
                continue
            ap_idx = np.where(self.cluster_matrix[m, :] == 1)[0]
            if ap_idx.size == 0:
                continue
            front_rate_user[m, ap_idx] = r_fnk[ap_idx, k]

        # Diagnostics
        active_links = int(np.sum(chi))
        used = front_rate_user[front_rate_user > 0]
        avg_rate = float(np.mean(used)) if used.size > 0 else 0.0
        # print(f"\n[Front Haul] Cluster Size: {self.cluster_size}")
        # print(f"Active Links: {active_links}, Avg Rate: {avg_rate/1e6:.2f} Mbps")
        return front_rate_user




    def seed(self, seed=None):
        self.np_random, seed = gym.utils.seeding.np_random(seed)
        return [seed]
    
    def render(self, mode='human'):
        pass

    def reset(self, seed=None, options=None):
        np.random.seed(seed)  
        observation = np.zeros([self.agent_num, self.obs_dim])
        for i in range(self.n_agents):#2*3
            observation[i] = np.random.uniform(low=self.obs_low, high=self.obs_high, size=(self.obs_dim,))
                # Reset episode energy counters
        self._ep_energy_sum = 0.0
        self._ep_energy_cnt = 0
        return self.wrap(observation)
    
    def calculate_delays(self, action):
        """
        Compute delay and energy components for one step.
        """
        omega_current = np.zeros([self.M_sim])  # Offloading decision
        p_current     = np.zeros([self.M_sim])  # Transmit power
        p_level       = self.P_max / 4          # Power level

        # Map actions to offloading and power
        for i in range(self.M_sim):
            omega_current[i], p_current[i] = self.action_mapping(action[i])
            if omega_current[i] == 0:
                p_current[i] = 0.0
            elif self.action_space_type == "discrete":
                p_current[i] = (p_current[i] + 1) * p_level
            else:
                p_current[i] = float(p_current[i]) * self.P_max

        # Rate calculation
        uplink_rate_access = self.uplink_rate_cal(p_current, omega_current)       # (M,1)
        front_rate_user    = self.front_rate_cal(omega_current)                   # AP-to-CPU link rates

        # Delay calculation
        # Local computing delay
        local_delay = np.zeros((self.M_sim, 1))
        for i in range(self.M_sim):
            if omega_current[i] == 0:
                local_delay[i, 0] = self.Task_density[0, i] * self.Task_size[0, i] / self.C_user[0, i]

        # Uplink delay
        uplink_delay = np.zeros((self.M_sim, 1))
        rate_vec     = uplink_rate_access[:, 0]
        task_bits    = self.Task_size[0, :self.M_sim]
        active_uplink = (omega_current != 0) & (rate_vec > 0)
        uplink_delay[active_uplink, 0] = task_bits[active_uplink] / rate_vec[active_uplink]

        # Fronthaul delay using the bottleneck AP link
        front_delay = np.zeros((self.M_sim, 1))
        for i in range(self.M_sim):
            if omega_current[i] != 0:
                ap_idx = np.where(self.cluster_matrix[i, :] == 1)[0]
                if ap_idx.size > 0:
                    rates = front_rate_user[i, ap_idx]
                    rates = np.maximum(rates, 1e-12)
                    front_delay[i, 0] = self.Task_size[0, i] / np.min(rates)

        # Processing delay via convex CPU allocation
        task_mat = np.zeros([self.M_sim, self.K])
        for i in range(self.M_sim):
            if omega_current[i] != 0:
                CPU_id = int(omega_current[i] - 1)
                task_mat[i, CPU_id] = self.Task_size[0, i] * self.Task_density[0, i]

        actual_C = np.zeros([self.M_sim, self.K])
        for i in range(self.K):
            serve_user_id, serve_user_task, _local_delay, _uplink_delay, _front_delay = [], [], [], [], []
            for j in range(self.M_sim):
                if task_mat[j, i] != 0:
                    serve_user_id.append(j)
                    serve_user_task.append(task_mat[j, i])
                    _local_delay.append(local_delay[j, 0])
                    _uplink_delay.append(uplink_delay[j, 0])
                    _front_delay.append(front_delay[j, 0])
            if len(serve_user_id) == 0:
                continue
            C = cp.Variable(len(serve_user_id))
            _process_delay = cp.multiply(serve_user_task, cp.inv_pos(C))
            _local_delay   = np.array(_local_delay)
            _uplink_delay  = np.array(_uplink_delay)
            _front_delay   = np.array(_front_delay)
            func = cp.Minimize(cp.sum(cp.maximum(_local_delay, _uplink_delay + _process_delay + _front_delay)))
            cons = [0 <= C, cp.sum(C) <= self.C_edge[i, 0]]
            prob = cp.Problem(func, cons)
            prob.solve(solver=cp.SCS, verbose=False)
            if C.value is not None:
                for k, uid in enumerate(serve_user_id):
                    actual_C[uid, i] = C.value[k]

        actual_process_delay = np.zeros((self.M_sim, 1))
        for i in range(self.M_sim):
            if omega_current[i] != 0:
                CPU_id = int(omega_current[i] - 1)
                denom = max(np.sum(actual_C[i, :]), 1e-12)
                actual_process_delay[i, 0] = task_mat[i, CPU_id] / denom

        # Total delay
        total_delay = np.zeros((self.M_sim, 1))
        for i in range(self.M_sim):
            total_delay[i, 0] = np.maximum(
                local_delay[i, 0],
                uplink_delay[i, 0] + front_delay[i, 0] + actual_process_delay[i, 0]
            )

        # Energy components
        uplink_energy     = np.zeros((self.M_sim, 1))
        fronthaul_energy  = np.zeros((self.M_sim, 1))
        cpu_energy_local  = np.zeros((self.M_sim, 1))
        cpu_energy_mec    = np.zeros((self.M_sim, 1))
        hover_energy      = np.zeros((self.M_sim, 1))   # Diagnostic only

        for i in range(self.M_sim):
            cycles_i = self.Task_size[0, i] * self.Task_density[0, i]

            if omega_current[i] == 0:
                # Local processing energy
                f_user = float(self.C_user[0, i])
                cpu_energy_local[i, 0] = self.kappa_proc * (f_user ** 2) * cycles_i
                # Other components are zero
                uplink_energy[i, 0] = 0.0
                fronthaul_energy[i, 0] = 0.0
                cpu_energy_mec[i, 0]   = 0.0
                hover_energy[i, 0]     = 0.0
            else:
                # Uplink transmission energy
                r_ul = max(uplink_rate_access[i, 0], 1e-12)
                t_ul = self.Task_size[0, i] / r_ul
                uplink_energy[i, 0] = p_current[i] * t_ul

                # Fronthaul energy over the serving AP cluster
                e_fh = 0.0
                ap_idx = np.where(self.cluster_matrix[i, :] == 1)[0]
                for j in ap_idx:
                    r_fh = max(front_rate_user[i, j], 1e-12)
                    t_fh = self.Task_size[0, i] / r_fh
                    e_fh += self.p_ap * t_fh
                fronthaul_energy[i, 0] = e_fh

                # MEC processing energy
                f_mec = float(np.sum(actual_C[i, :]))
                cpu_energy_mec[i, 0] = self.kappa_proc * (f_mec ** 2) * cycles_i

                # Hovering energy for diagnostics
                # Use the same fronthaul delay metric as above
                t_proc = float(actual_process_delay[i, 0])
                t_fh_eff = float(front_delay[i, 0])
                hover_energy[i, 0] = self.p_hover * (t_ul + t_fh_eff + t_proc)

        # Total energy excluding hovering
        total_energy = uplink_energy + fronthaul_energy + cpu_energy_local + cpu_energy_mec

        return (
            total_delay, uplink_rate_access,
            local_delay, uplink_delay, front_delay, actual_process_delay,
            total_energy, uplink_energy, fronthaul_energy,
            cpu_energy_local, cpu_energy_mec, hover_energy,
            omega_current, p_current,
            actual_C
        )




    def step(self, action, args):
        """
        Environment step with delay reward and energy diagnostics.
        """
        self.step_num += 1
        self.scale = args['scale']
        action = self.unwrap(action)

        (total_delay, uplink_rate_access,
        local_delay, uplink_delay, front_delay, process_delay,
        total_energy, ul_energy, fh_energy, cpu_energy_local, cpu_energy_mec, hover_energy,
        omega_current, p_current, actual_C) = self.calculate_delays(action)

        # Termination flag
        done_flag = (self.step_num > 20)
        done = [done_flag] * self.M_sim

        # MAPPO and flat off-policy cooperative baselines should optimize the same
        # team-level objective; using per-agent local rewards for off-policy methods
        # makes their supervision denser and can inflate their apparent advantage.
        team_reward_algos = {"mappo", "maddpg", "matd3", "haddpg", "hatd3", "hasac", "had3qn"}

        # Base reward
        reward = [0.0 for _ in range(self.M_sim)]
        algo_name = self._resolve_algo_name()
        if algo_name in team_reward_algos:
            for i in range(self.M_sim):
                reward[i] = -0.9 * np.sum(total_delay) / self.M_sim + 0.1 * (self.tau_c - np.sum(total_delay) / self.M_sim)
        else:
            for i in range(self.M_sim):
                reward[i] = -0.9 * total_delay[i, 0] + 0.1 * (self.tau_c - total_delay[i, 0])
        # print("reward",np.mean(reward))
        # Main statistics
        Average_Total_Delay = float(np.sum(total_delay) * 1000 / self.M_sim)         # ms
        Average_Uplink_Rate = float(np.sum(uplink_rate_access) / (self.M_sim * 1e6)) # Mbps
        BOT = self.compute_bot(total_delay)

        # Diagnostic metrics
        # Mean delays in seconds
        avg_ul_delay   = float(np.mean(uplink_delay))
        avg_fh_delay   = float(np.mean(front_delay))
        avg_proc_delay = float(np.mean(process_delay))
        avg_tot_delay  = float(np.mean(total_delay))

        # Mean energy per user per step
        avg_total_energy_J = float(np.mean(total_energy))
        avg_ul_energy_J    = float(np.mean(ul_energy))
        avg_fh_energy_J    = float(np.mean(fh_energy))
        avg_cpu_local_J    = float(np.mean(cpu_energy_local))
        avg_cpu_mec_J      = float(np.mean(cpu_energy_mec))
        avg_hover_J_diag   = float(np.mean(hover_energy))  # Diagnostic only

        # Energy per bit
        total_bits = float(np.sum(self.Task_size[0, :self.M_sim]))
        energy_per_bit = float(np.sum(total_energy) / max(total_bits, 1e-12))

        # Energy-delay metrics
        EDP  = float(np.mean(total_energy[:, 0] * total_delay[:, 0]))
        E2DP = float(np.mean((total_energy[:, 0] ** 2) * total_delay[:, 0]))

        # Cluster-size statistics
        Xi_all  = np.sum(self.cluster_matrix[:self.M_sim, :], axis=1)
        Xi_mean = float(np.mean(Xi_all))
        Xi_min  = int(np.min(Xi_all))
        Xi_max  = int(np.max(Xi_all))

        # Offloading ratio
        offload_ratio = float(np.mean((omega_current != 0).astype(float)))

        # Delay percentiles
        def _pct(x, q):
            x = np.asarray(x).reshape(-1)
            x = x[np.isfinite(x)]
            return float(np.percentile(x, q)) if x.size > 0 else float('nan')

        # Per-slot snapshot
        snapshot_payload = {
            "slot_id": int(self.step_num),
            "task_size_bits": np.asarray(self.Task_size[0, :self.M_sim]).reshape(-1).tolist(),
            "task_density": np.asarray(self.Task_density[0, :self.M_sim]).reshape(-1).tolist(),
            "deadline_s": np.asarray(self.tau_c_user[:self.M_sim]).reshape(-1).tolist(),
            "omega_current": np.asarray(omega_current).reshape(-1).astype(int).tolist(),
            "p_current_W": np.asarray(p_current).reshape(-1).tolist(),
            "cluster_matrix": np.asarray(self.cluster_matrix[:self.M_sim, :self.N_sim]).astype(int).tolist(),
            "uplink_rate_bps": np.asarray(uplink_rate_access).reshape(-1).tolist(),
            "local_delay_s": np.asarray(local_delay).reshape(-1).tolist(),
            "uplink_delay_s": np.asarray(uplink_delay).reshape(-1).tolist(),
            "front_delay_s": np.asarray(front_delay).reshape(-1).tolist(),
            "process_delay_s": np.asarray(process_delay).reshape(-1).tolist(),
            "total_delay_s": np.asarray(total_delay).reshape(-1).tolist(),
            "total_energy_J": np.asarray(total_energy).reshape(-1).tolist(),
            "ul_energy_J": np.asarray(ul_energy).reshape(-1).tolist(),
            "fh_energy_J": np.asarray(fh_energy).reshape(-1).tolist(),
            "cpu_energy_local_J": np.asarray(cpu_energy_local).reshape(-1).tolist(),
            "cpu_energy_mec_J": np.asarray(cpu_energy_mec).reshape(-1).tolist(),
            "hover_energy_J": np.asarray(hover_energy).reshape(-1).tolist(),
            "actual_C": np.asarray(actual_C).tolist(),
            "C_edge_Hz": np.asarray(self.C_edge).reshape(-1).tolist(),
            "M_sim": int(self.M_sim),
            "N_sim": int(self.N_sim),
            "K_sim": int(np.asarray(self.C_edge).reshape(-1).shape[0]),
        }

        metrics = {
            # Average rate and BOT
            "avg_uplink_rate_Mbps": Average_Uplink_Rate,
            "BOT": BOT,

            # Average delays
            "avg_ul_delay_s":   avg_ul_delay,
            "avg_fh_delay_s":   avg_fh_delay,
            "avg_proc_delay_s": avg_proc_delay,
            "avg_total_delay_s": avg_tot_delay,

            # Average energy
            "avg_total_energy_J": avg_total_energy_J,
            "avg_ul_energy_J":    avg_ul_energy_J,
            "avg_fh_energy_J":    avg_fh_energy_J,
            "avg_cpu_local_energy_J": avg_cpu_local_J,
            "avg_cpu_mec_energy_J":   avg_cpu_mec_J,
            "avg_hover_energy_J_diag": avg_hover_J_diag,  # Diagnostic only

            # Energy-delay metrics
            "energy_per_bit_J_per_bit": energy_per_bit,
            "avg_EDP_Js":  EDP,
            "avg_E2DP_J2s": E2DP,

            # Cluster and usage metrics
            "cluster_size_mean": Xi_mean,
            "cluster_size_min":  Xi_min,
            "cluster_size_max":  Xi_max,
            "offload_ratio":     offload_ratio,

            # Delay percentiles
            "ul_delay_p50_s":   _pct(uplink_delay, 50),
            "ul_delay_p90_s":   _pct(uplink_delay, 90),
            "fh_delay_p50_s":   _pct(front_delay, 50),
            "fh_delay_p90_s":   _pct(front_delay, 90),
            "proc_delay_p50_s": _pct(process_delay, 50),
            "proc_delay_p90_s": _pct(process_delay, 90),
            "ttl_delay_p50_s":  _pct(total_delay, 50),
            "ttl_delay_p90_s":  _pct(total_delay, 90),
            # Per-slot snapshot
            "snapshot_payload": snapshot_payload,
        }

        # Lagrangian energy penalty
        # Fallback defaults
        if not hasattr(self, "lambda_energy"): self.lambda_energy = 0.0
        if not hasattr(self, "lambda_lr"):     self.lambda_lr = 0.05
        if not hasattr(self, "energy_budget"): self.energy_budget = 0.035
        if not hasattr(self, "ema_beta"):      self.ema_beta = 0.9
        if not hasattr(self, "energy_ema"):    self.energy_ema = self.energy_budget
        if not hasattr(self, "_ep_energy_sum"): self._ep_energy_sum = 0.0
        if not hasattr(self, "_ep_energy_cnt"): self._ep_energy_cnt = 0

        coef = 0.05  # Penalty scaling factor
        c_t = avg_total_energy_J

        if algo_name in team_reward_algos:
            # Team-level excess energy penalty
            excess_team = max(0.0, avg_total_energy_J - self.energy_budget)
            penalty_team = self.lambda_energy * excess_team
            for i in range(self.M_sim):
                reward[i] -= coef * penalty_team
        else:
            # Individual excess energy penalty
            # total_energy shape: (M_sim, 1)
            energy_i = np.asarray(total_energy).reshape(-1)           # (M_sim,)
            excess_i = np.maximum(0.0, energy_i - self.energy_budget) # Individual excess
            penalty_i = self.lambda_energy * excess_i                 # Individual penalty
            for i in range(self.M_sim):
                reward[i] -= float(coef * penalty_i[i])

        # Accumulate episode energy
        self._ep_energy_sum += c_t
        self._ep_energy_cnt += 1

        # Observation and state update
        sub_agent_info = []
        observation = np.zeros([self.agent_num, self.obs_dim], dtype=np.float32)
        state = []
        for i in range(self.agent_num):
            if self.step_num != 1:
                observation[i, 0] = self.omega_last[i]
                observation[i, 1] = self.p_last[i]
                observation[i, 2] = self.delay_last[i, 0]
            sub_agent_info.append({})
            state.append(observation[i].flatten())

        state_vector = np.concatenate(state).flatten()
        self.state.append(state_vector)
        if len(self.state) > 5:
            self.state.pop(0)

        self.delay_last = total_delay
        self.omega_last = omega_current
        self.p_last     = p_current

        # Return format
        return (
            self.wrap(observation),
            self.wrap(reward),
            self.wrap(done),
            self.wrap(done),          # Legacy termination output
            self.wrap(sub_agent_info),
            Average_Total_Delay,      # ms
            Average_Uplink_Rate,      # Mbps
            BOT,
            action,
            metrics
        )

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
    
    def close(self):
        pass
