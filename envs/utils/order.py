import numpy as np
def unwrap(d):
        return list(d.values())
def order_preserving_quantization7(action, x, K=10):#order7
        N = x.shape[0]  # 用户数量
        action_sets = []  # 存储 K 个候选动作集合
        action_sets.append(unwrap(action))

        # 2. 基于概率分布生成剩余 K-1 个候选集合
        for _ in range(1, K):
            sampled_action = np.array([
                np.random.choice(x.shape[1], p=x[i]) for i in range(N)  # 对每个用户按概率采样
            ])
            action_sets.append(sampled_action)
        return action_sets
import torch
import torch.nn as nn
# def order_preserving_quantization6(action, x,K=10,threshold_p=1/10):#order6
#     N = x.shape[0]  # 用户数量
#     action_sets = []  # 存储 K 个候选动作集合

#     # 1. 初始动作选择
#     initial_action = unwrap(action)  # 解包初始动作
#     action_sets.append(initial_action)  # 初始动作集合
#     flatten_prob = torch.tensor(x).view(-1, 1)
#     # Try use average as threshold
#     CUTOFF_PROB = threshold_p

#     threshold_0 = torch.full(flatten_prob.shape, fill_value=threshold_p, dtype=torch.float32)

#     # DIST = abs(Euclidean Distance(p - threshold_p)), 排序
#     _, idx_list = torch.sort(nn.functional.pairwise_distance(threshold_0, flatten_prob, p=2))
#     # print(f"flatten_prob:{flatten_prob}")
#     # print(f"idx_list:{idx_list}")

#     # 生成K个新解
#     for i in range(K-1):
#         new_sol = initial_action.copy()

#         # 选择新的threshold, DIST中第i大的prob, 作为新的threshold
#         idx = idx_list[i]
#         threshold = flatten_prob[idx]
#         # print(f"threshold:{threshold}")

#         # 规则：
#         # prob > threshold -> 1
#         # prob = threshold and threshold <= CUTOFF_PROB -> 1
#         # prob = threshold and threshold > CUTOFF_PROB -> 0
#         # prob < threshold -> 0
#         for ii, row in enumerate(x):
#             selected = False
#             # 遍历当前行的每一列，先检查第一个生成规则
#             for ij, prob_compare in enumerate(row):
#                 if prob_compare > threshold:
#                     new_sol[ii] = ij
#                     selected = True
#                     # print("1")
#                     break
#             if not selected:
#                 # 如果第一个规则没有满足，检查第二个生成规则
#                 for ij, prob_compare in enumerate(row):
#                     if prob_compare == threshold and prob_compare <=CUTOFF_PROB:
#                         new_sol[ii] = ij
#                         selected = True
#                         # print("2")
#                         break
#             # if not selected:
#                 # 如果第一个和第二个规则都没有满足，使用第三个规则
#                 # new_sol[ii] = 0 # 或者执行第三个规则的其他逻
#                 # new_sol[ii] = np.random.choice(range(len(row)), p=row)
#                 # print("3")
#         action_sets.append(new_sol)  # 添加到候选集合
#     return action_sets
# #采用 Softmax 方法，对每个 prob 值加权，使动作选择不完全依赖于规则顺序，而是根据权重动态调整优先级。例如：
# def order_preserving_quantization6(action, x,K=10,threshold_p=1/10):#order6
#     N = x.shape[0]  # 用户数量
#     action_sets = []  # 存储 K 个候选动作集合
#     print("x,x.shape",x,x.shape)
#     # 1. 初始动作选择
#     initial_action = unwrap(action)  # 解包初始动作
#     action_sets.append(initial_action)  # 初始动作集合
#     flatten_prob = torch.tensor(x).view(-1, 1)
#     print("flatten_prob",flatten_prob,flatten_prob.shape)
#     # Try use average as threshold
#     CUTOFF_PROB = threshold_p

#     threshold_0 = torch.full(flatten_prob.shape, fill_value=threshold_p, dtype=torch.float32)

#     # DIST = abs(Euclidean Distance(p - threshold_p)), 排序
#     _, idx_list = torch.sort(nn.functional.pairwise_distance(threshold_0, flatten_prob, p=2))
#     # print(f"flatten_prob:{flatten_prob}")
#     # print(f"idx_list:{idx_list}")
#     step = max(len(idx_list) // (K - 1), 1)

#     # 生成K个新解
#     for i in range(K-1):
#         new_sol = initial_action.copy()

#         # 选择新的threshold, DIST中第i大的prob, 作为新的threshold
#         # idx = idx_list[i]
#         idx = idx_list[i * step]
#         threshold = flatten_prob[idx]
#         for ii, row in enumerate(x):
#             selected = False
#     # 计算软排序权重
#             exp_probs = np.exp(row / 0.1)  # 温度参数 0.1 控制分布的平滑程度
#             weights = exp_probs / exp_probs.sum()
    
#     # 使用权重进行随机选择
#             for _ in range(len(row)):
#                 ij = np.random.choice(range(len(row)), p=weights)
#                 prob_compare = row[ij]
#                 if prob_compare > threshold:
#                     new_sol[ii] = ij
#                     selected = True
#                     break
#             if not selected:
#                 for _ in range(len(row)):
#                     ij = np.random.choice(range(len(row)), p=weights)
#                     prob_compare = row[ij]
#                     if prob_compare == threshold and prob_compare <= CUTOFF_PROB:
#                         new_sol[ii] = ij
#                         selected = True
#                         break
#             # if not selected:
#             #     new_sol[ii] = 0
#         action_sets.append(new_sol)
#     return action_sets
#需要保证绝对的公平性，可以对动作的优先级进行轮换。例如，每个智能体从不同的动作开始进行规则检测，
def order_preserving_quantization6(action, x,K=10,threshold_p=1/10):#order6
    x=x[0]
    N = x.shape[0]  # 用户数量
    # print("N",N)
    action_sets = []  # 存储 K 个候选动作集合

    # 1. 初始动作选择
    initial_action = unwrap(action)  # 解包初始动作
    action_sets.append(initial_action)  # 初始动作集合
    flatten_prob = torch.tensor(x).view(-1, 1)
    # Try use average as threshold
    CUTOFF_PROB = threshold_p

    threshold_0 = torch.full(flatten_prob.shape, fill_value=threshold_p, dtype=torch.float32)

    # DIST = abs(Euclidean Distance(p - threshold_p)), 排序
    _, idx_list = torch.sort(nn.functional.pairwise_distance(threshold_0, flatten_prob, p=2))
    # print(f"flatten_prob:{flatten_prob}")
    # print(f"idx_list:{idx_list}")

    # 生成K个新解
    # step = max(len(idx_list) // (K - 1), 1) 
    for i in range(K-1):
        new_sol = initial_action.copy()

        # 选择新的threshold, DIST中第i大的prob, 作为新的threshold
        idx = idx_list[i]
        # idx = idx_list[i * step] 
        threshold = flatten_prob[idx]
        # print(f"threshold:{threshold}")
        # print(f"x:{x}")
        for ii, row in enumerate(x):
            selected = False
            offset = ii % len(row)
            indices = [(offset + i) % len(row) for i in range(len(row))]
            for ij in indices:
                prob_compare = torch.tensor(row[ij])
                # print(f"prob_compare:{prob_compare}")
                if prob_compare > threshold:
                    new_sol[ii] = ij
                    selected = True
                    break
            if not selected:
                for ij in indices:
                    prob_compare = torch.tensor(row[ij])
                    if prob_compare == threshold and prob_compare <= CUTOFF_PROB:
                        new_sol[ii] = ij
                        selected = True
                        break
            # if not selected:
            #     new_sol[ii] = 0  # 第三个规则
        action_sets.append(new_sol)
    
    return action_sets

# for ii, row in enumerate(x):
#             selected = False

#             for ij, prob_compare in enumerate(row):
#                 if prob_compare > threshold:
#                     new_sol[ii] = ij
#                     selected = True
#                     break
#                 elif prob_compare == threshold:
#                     if threshold > CUTOFF_PROB:
#                         continue
#                     new_sol[ii] = ij
#                     selected = True
#                     break
            
#             # if not selected:
#             #     new_sol[ii] = 0  # 第三个规则
#         action_sets.append(new_sol)
    
#     return action_sets


def order_preserving_quantization5(action, x, K=10):#order5
    N = x.shape[0]  # 用户数量
    action_sets = []  # 存储 K 个候选动作集合

    # 1. 初始动作选择
    initial_action =unwrap(action)  # 解包初始动作
    action_sets.append(initial_action)  # 初始动作集合
    sorted_actions = np.argsort(-x, axis=1)  # 每个用户的动作按概率降序排序

    # 2. 逐个替换用户为其第二大概率动作
    for k in range(1, N+1):
        candidate_set = np.copy(initial_action)  # 基于初始集合复制
        user_idx = (k - 1) % N  # 按顺序替换用户（循环）
        candidate_set[user_idx] = sorted_actions[user_idx][1]  # 替换为第二大概率动作
        action_sets.append(candidate_set)  # 添加到候选集合
    return action_sets

def order_preserving_quantization4(action, x, K=10):#order4
    N = x.shape[0]  # 用户数量
    action_sets = []  # 存储 K 个候选动作集合

    # 1. 初始动作选择
    action_sets.append(unwrap(action))  # 初始动作集合
    sorted_actions = np.argsort(-x, axis=1)  # 每个用户的动作按概率降序排序

    for k in range(1, K):
        candidate_set = np.copy(unwrap(action))  # 从初始动作集合复制

        if k == 1:
            # 奇数用户选择最大概率，偶数用户选择第二大概率
            for i in range(N):
                candidate_set[i] = sorted_actions[i][1 if i % 2 == 0 else 0]
        elif k == 2:
            # 奇数用户选择第二大概率，偶数用户选择最大概率
            for i in range(N):
                candidate_set[i] = sorted_actions[i][0 if i % 2 == 0 else 1]
        elif k == 3:
            # 奇数用户选择第二大概率，偶数用户选择第三大概率
            for i in range(N):
                candidate_set[i] = sorted_actions[i][2 if i % 2 == 0 else 1]
        elif k == 4:
            # 奇数用户选择第三大概率，偶数用户选择第二大概率
            for i in range(N):
                candidate_set[i] = sorted_actions[i][1 if i % 2 == 0 else 2]
        elif k == 5:
            # 用户在前三大概率中随机选择
            for i in range(N):
                candidate_set[i] = sorted_actions[i][np.random.choice(3)]
        elif k == 6:
            # 奇数用户选择第四大概率，偶数用户选择前三中随机值
            for i in range(N):
                candidate_set[i] = (
                    sorted_actions[i][3]
                    if i % 2 != 0 and sorted_actions.shape[1] > 3
                    else sorted_actions[i][np.random.choice(3)]
                )
        elif k == 7:
            # 用户在后四大概率动作中随机选择
            for i in range(N):
                candidate_set[i] = sorted_actions[i][np.random.choice(4, replace=True)]
        elif k == 8:
            # 循环选择排名规则，用户依次选择第 (k % 4) + 1 的概率动作
            for i in range(N):
                candidate_set[i] = sorted_actions[i][(k % 4)]
        elif k == 9:
            # 在现有动作集合中随机扰动 10% 用户动作
            for i in range(int(N * 0.1)):
                idx = np.random.randint(0, N)
                candidate_set[idx] = sorted_actions[idx][np.random.choice(M)]
        elif k == 10:
            # 全局扰动：随机用户选择概率排名靠后的动作
            for i in range(N):
                candidate_set[i] = sorted_actions[i][np.random.choice(M)]

        action_sets.append(candidate_set)
    return action_sets


def order_preserving_quantization3(action, x, K=5):#order3
    N = x.shape[0]  # 用户数量
    action_sets = []  # 存储 K 个候选动作集合

    # 1. 初始动作选择
    action_sets.append(unwrap(action))  # 初始动作集合
    sorted_actions = np.argsort(-x, axis=1)  # 每个用户的动作按概率降序排序

    for k in range(1, K):
        candidate_set = np.copy(unwrap(action))  # 从初始动作集合复制

        if k == 1:
            # 奇数用户选择最大概率，偶数用户选择第二大概率
            for i in range(N):
                if i % 2 == 0:  # 偶数用户
                    candidate_set[i] = sorted_actions[i][1]
                else:  # 奇数用户
                    candidate_set[i] = sorted_actions[i][0]
        elif k == 2:
            # 奇数用户选择第二大概率，偶数用户选择最大概率
            for i in range(N):
                if i % 2 == 0:  # 偶数用户
                    candidate_set[i] = sorted_actions[i][0]
                else:  # 奇数用户
                    candidate_set[i] = sorted_actions[i][1]
        elif k == 3:
            # 奇数用户选择第二大概率，偶数用户选择第三大概率
            for i in range(N):
                if i % 2 == 0:  # 偶数用户
                    candidate_set[i] = sorted_actions[i][2]
                else:  # 奇数用户
                    candidate_set[i] = sorted_actions[i][1]
        elif k == 4:
            # 奇数用户选择第三大概率，偶数用户选择第二大概率
            for i in range(N):
                if i % 2 == 0:  # 偶数用户
                    candidate_set[i] = sorted_actions[i][1]
                else:  # 奇数用户
                    candidate_set[i] = sorted_actions[i][2]

        action_sets.append(candidate_set)
    return action_sets

def order_preserving_quantization2(action,x, K=10):#order2
    N = x.shape[0]  # 用户数量
    action_sets = []  # 存储 K 个候选动作集合

    # 1. 初始动作选择
    action_sets.append(unwrap(action))

    sorted_actions = np.argsort(-x, axis=1)  # 对每个用户的动作按照概率排序

    # 3. 生成 K 个候选动作集合
    for k in range(1, K):
        candidate_set = np.copy(unwrap(action))  # 复制初始动作集合

        # 对每个用户，替换选定的动作
        for i in range(N):
            sorted_indices = sorted_actions[i]  # 获取当前用户动作的排序索引
            candidate_set[i] = sorted_indices[k]  # 替换当前用户的动作为排序后的第 k 个动作

        action_sets.append(candidate_set)
    return action_sets