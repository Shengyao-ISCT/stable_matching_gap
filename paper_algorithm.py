#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
paper_algorithm.py — 论文核心算法完整复现 (附逐行论文页码与伪代码行号对照注释)
================================================================================
对应论文 (Reference Paper):
  Yao Sheng & Yu Yokoi, "Stable Matchings with Minimum Utility Gap", ISAAC 2026.

功能说明 (What this file does):
  这个文件【纯粹负责复现论文中的算法】，不负责造题。
  它按论文第 3 节 (Preliminaries) 和第 4 节 (Proposed Algorithm) 的顺序，包含：
    1. 前置模块 (Page 49:5 - 49:8):
       - 计算学生最优稳定匹配 M_0 与学生最差稳定匹配 M_z (Gale-Shapley 算法)
       - 沿着单条消除路径 M_0 -> M_z 快速提取所有旋转 R(I) (Theorem 8, Page 49:6)
       - 利用个体链 C(a) 的全序性与触发顺序构建旋转有向图 G = (R(I), A_G) (Definition 9 & Lemma 13)
       - 提取每个个体的旋转偏序链 C(a) 并计算效用序列 \hat{v}_a(\rho_i^a) (Section 4.2, Page 49:8)
    2. 核心子程序 Algorithm 1: Interval Feasibility (Page 49:9, Lines 1-14)
       - 给定效用区间 [B_low, B_high]，在 O(n^2) 时间内判断是否存在满足该区间的稳定匹配
    3. 主算法 Algorithm 2: Main Algorithm (Page 49:10, Lines 1-14)
       - 通过双指针滑动窗口 (Sliding Window)，在 O(n^4) 时间内求出最小化 \Delta_diff 或 \Delta_rat 的稳定匹配

如何运行 (How to run in VS Code):
  1. 先确保同一个文件夹下有 `benchmark_instances.json`（如果没有，先运行一次 `make_data.py`）。
  2. 打开本文件 `paper_algorithm.py`，点击 VS Code 右上角的 ▷ (Run Python File) 按钮。
  3. 终端会秒级打印 Algorithm 2 求出的最优解，并与理论答案自动核对！
================================================================================
"""

from __future__ import annotations
import argparse
import copy
import json
from typing import Dict, List, Set, Tuple, Optional, Any


# ==============================================================================
# 模块一：前置基础算法 (Section 2 & Section 3, Page 49:4 - 49:8)
# 用于执行 Algorithm 2 的第 1-2 行：构造 M_0、旋转集合 R(I)、旋转有向图 G 和个体链 C(a)
# ==============================================================================

def evaluate_utility_va(
    partner_set_X: List[int],
    weights_a: Dict[int, float],
    utility_type: str,
) -> float:
    """
    对应论文 Page 49:4 Section 2 (Problem Setting) 中的效用函数 v_a(X):
    - Total Utility (总和效用): v_a(X) = \sum_{x \in X} w_a(x)
    - Average Value (平均效用): v_a(X) = \frac{1}{|X|} \sum_{x \in X} w_a(x)，当 X 为空集时为 0
    """
    if not partner_set_X:
        return 0.0
    total_weight = sum(weights_a[x] for x in partner_set_X)
    if utility_type == "total":
        return float(total_weight)
    elif utility_type == "average":
        return float(total_weight) / len(partner_set_X)
    else:
        raise ValueError(f"未知的效用类型 (Unknown utility_type): {utility_type}")


def compute_student_optimal_M0(
    num_s: int,
    num_l: int,
    cap_s: List[int],
    cap_l: List[int],
    pref_s: List[List[int]],
    pref_l: List[List[int]],
) -> Dict[str, List[List[int]]]:
    """
    对应论文 Page 49:5 Theorem 3 下方定义:
      "Let M_0 denote the maximum element in (S(I), \succeq_S).
       We call M_0 the student-optimal stable matching."
    使用多对多 Gale-Shapley 延迟接受算法 (Deferred Acceptance) 求解学生最优稳定匹配 M_0。
    """
    rank_l = [{s: idx for idx, s in enumerate(pref_l[l])} for l in range(num_l)]
    rank_s = [{l: idx for idx, l in enumerate(pref_s[s])} for s in range(num_s)]

    next_proposal_idx = [0] * num_s # 记录每个学生“下一步该向自己志愿表里的第几个实验室投简历了”, [0] * 4 的意思就是把 [0] 复制 4 份，直接变成 [0, 0, 0, 0].
    held_by_l: List[Set[int]] = [set() for _ in range(num_l)] # 记录每个实验室 l 当前持有的学生集合, 因为算法还没开始，没有任何人配对成功，所以每个人手里都是一个空集合 set().
    matched_s: List[Set[int]] = [set() for _ in range(num_s)] # 记录每个学生 s 当前匹配的实验室集合.

    queue = [
        s for s in range(num_s)
        if len(matched_s[s]) < cap_s[s] and next_proposal_idx[s] < len(pref_s[s])
    ]# 记录所有“尚未满员且还有实验室可投简历”的学生 s，作为 Gale-Shapley 算法的主循环队列。

    while queue:
        s = queue.pop(0) # 取出队列中的第一个学生 s，准备让他向下一个实验室投简历。
        while len(matched_s[s]) < cap_s[s] and next_proposal_idx[s] < len(pref_s[s]): # 只要学生 s 还没满员，且还有实验室可投简历，就继续循环。
            l = pref_s[s][next_proposal_idx[s]] # 学生 s 向自己志愿表里的第 next_proposal_idx[s] 个实验室 l 投简历。
            next_proposal_idx[s] += 1
            if s not in rank_l[l]: # 如果实验室 l 的偏好表里没有学生 s，说明 l 不愿意接纳 s，直接跳过。
                continue

            if len(held_by_l[l]) < cap_l[l]: # 如果实验室 l 还没满员，直接接纳学生 s。
                held_by_l[l].add(s)
                matched_s[s].add(l)
            else:
                worst_s = max(held_by_l[l], key=lambda x: rank_l[l][x]) # 找出实验室 l 当前持有的学生中最差的学生 worst_s。
                if rank_l[l][s] < rank_l[l][worst_s]:
                    held_by_l[l].remove(worst_s)
                    matched_s[worst_s].remove(l)
                    held_by_l[l].add(s)
                    matched_s[s].add(l)
                    if (
                        len(matched_s[worst_s]) < cap_s[worst_s]
                        and next_proposal_idx[worst_s] < len(pref_s[worst_s])
                        and worst_s not in queue
                    ): # 如果被踢出的学生 worst_s 还没满员，且还有实验室可投简历，就把他重新加入队列 queue，等待下一轮投简历。
                        queue.append(worst_s)

    return {
        "S": [sorted(list(matched_s[s]), key=lambda l: rank_s[s][l]) for s in range(num_s)], 
        # 其实 sorted() 可以直接接收集合并输出列表，这里写 list() 主要是为了代码可读性，强调转为列表
        # sorted() 对个体 s 匹配到的所有元素进行排序，而排序的依据就是后面的 key=lambda ...
        # key= 为按照自定义的规则（比如某个字典里的排名、偏好权重）来排序, 根据算出来的分值从小到大排序.
        # lambda l:  这是一个匿名函数（没有名字的临时小函数）。l (或者随便叫什么名字)是这个函数的输入参数, 代表 matched_s[s] 列表中的每一个元素; rank_s[s][l] 是函数的返回值
        "L": [sorted(list(held_by_l[l]), key=lambda s: rank_l[l][s]) for l in range(num_l)],
    }


def find_exposed_rotations_in_M(
    matching: Dict[str, List[List[int]]],
    num_s: int,
    num_l: int,
    cap_l: List[int],
    pref_s: List[List[int]],
    pref_l: List[List[int]],
) -> List[List[Tuple[int, int]]]:
    """
    对应论文 Page 49:5 - 49:6 Definition 4 (Rotation / 暴露的旋转):
    旋转是一个有序对列表 \rho = ((s_0, l_0), ..., (s_{t-1}, l_{t-1}))，满足：
      1. 每个配对 (s_i, l_i) 都在当前稳定匹配 M 中，且每个个体最多出现一次；
      2. |M(l_i)| = q_{l_i}（实验室 l_i 满员），且 s_i 是 l_i 当前所有搭档里最差的学生；
      3. l_i 是学生 s_{i+1} 在所有“未与 s_{i+1} 匹配、但愿意接纳 s_{i+1}”的实验室中最喜欢的一个
         （愿意接纳指：|M(l)| < q_l，或者 l 喜欢 s_{i+1} 胜过 M(l) 中的某个现有学生）。
    """
    rank_l = [{s: idx for idx, s in enumerate(pref_l[l])} for l in range(num_l)]
    ms = [set(partners) for partners in matching["S"]] # 记录每个学生 s 当前匹配的实验室集合, 方便后续快速查找和判断.
    # 内层的方括号 ["S"]：字典取值（索引访问）. 访问字典（dict）标准语法，表示“从字典 matching 中，取出键（Key）为 "S" 所对应的值（Value）”. e.g. matching["S"]为[['Lab_B', 'Lab_A'], ['Lab_C']].
    # 最外层的方括号 [ ... ]：列表推导式（生成新列表）. 遍历 matching["S"] 里的每一个元素（每次取出来赋值给变量 partners）, 把取出来的 partners 通过 set(partners) 转换成一个集合（set）, 把转换好的一个个集合，全部装进这个最外层的方括号里，最终打包成一个新列表赋值给 ms.e.g. ms = [{ 'Lab_B', 'Lab_A' }, { 'Lab_C' }]. (列表套集合)
    ml = [set(partners) for partners in matching["L"]]

    # 条件 2：对每个满员的实验室 l，记录它当前最差的学生 worst_in_l[l]
    worst_in_l: Dict[int, int] = {} # = {}（实际赋值）：创建一个空字典，并赋值给前面的变量。
    # 第一个int是key(输入)(l)，第二个int是value(输出)(worst_s). 字典的形式为 {l: worst_s, ...}, 例如 {0: 2, 1: 5, 2: 3}，表示实验室0的最差学生是2，实验室1的最差学生是5，实验室2的最差学生是3。
    worst_rank_in_l: Dict[int, int] = {}
    for l in range(num_l):
        if len(ml[l]) == cap_l[l] and cap_l[l] > 0:
            w_s = max(ml[l], key=lambda s: rank_l[l][s]) # 找出实验室 l 当前持有的学生中最差的学生 worst_s。
            worst_in_l[l] = w_s
            worst_rank_in_l[l] = rank_l[l][w_s]

    # 条件 3：对每个学生 s，按其偏好表从高到低找第一个“未匹配但愿意接纳 s”的实验室 best_willing_l[s]
    best_willing_l: Dict[int, int] = {} #第一个int是key (s)，第二个int是value (l)
    for s in range(num_s):
        for l in pref_s[s]:
            if l in ms[s] or s not in rank_l[l]: # 如果实验室 l 已经是学生 s 的搭档，或者实验室 l 的偏好表里没有学生 s，说明 l 不愿意接纳 s，直接跳过。
                continue
            if len(ml[l]) < cap_l[l] or (
                l in worst_rank_in_l and rank_l[l][s] < worst_rank_in_l[l]
            ): # 如果实验室 l 还没满员，或者学生 s 比实验室 l 当前最差的学生更受欢迎，则说明 l 愿意接纳 s。
                best_willing_l[s] = l
                break

    # 沿着 s_{i+1} -> l_i = best_willing_l[s_{i+1}] -> s_i = worst_in_l[l_i] 追踪环路 (Cycle)
    exposed_rotations: List[List[Tuple[int, int]]] = []
    # Tuple（元组） 是一种基础的数据结构，用来把多个数据“打包”绑定在一起。表示固定搭配的一组数据,e.g.有序数对(x, y), 创建后不能增、删、改里面的元素.
    # List[Tuple[int, int]]（一个完整的 Rotation）, 长这样：[(0, 2), (1, 0), (2, 1)] （这是一个列表，里面有 3 个元组）。
    # 最外层：List[List[Tuple[int, int]]],所有暴露出来的rotation集合, 因为算法在当前阶段可能同时找出了不止一个（exposed rotations）
    seen_canonical: Set[Tuple[Tuple[int, int], ...]] = set()
    # 作用: 创建一个空集合，里面的元素都是“标准化的”rotation, 用来给已经找到的Rotation去重，防止被重复记录。
    # Tuple[Tuple[int, int], ...]: 如果一个元组里的元素个数不固定（可能由 2 对组成，也可能由 5 对组成），在 Python 类型注解里就会写成 Tuple[元素类型, ...]。
    # e.g.长这样：((0, 2), (1, 0), (2, 1))
    # 集合（set）里面的元素，必须是不可变类型（Immutable），绝对不能放列表（list）, 所以用tuple而不是list

    for start_s in range(num_s):
        path_pairs: List[Tuple[int, int]] = []
        visited_s: Dict[int, int] = {}
        curr_s = start_s

        while True:
            if curr_s not in best_willing_l:
                break
            l_prev = best_willing_l[curr_s]
            if l_prev not in worst_in_l:
                break
            s_prev = worst_in_l[l_prev]

            if curr_s in visited_s:
                idx = visited_s[curr_s]
                cycle_backward = path_pairs[idx:] # 记录从第一次访问 curr_s 到现在的所有配对 (s_i, l_i)，形成一个环路 (Cycle)
                if len(cycle_backward) >= 2:
                    cycle_forward = list(reversed(cycle_backward)) # 反转环路顺序，得到论文定义的旋转 \rho = ((s_0, l_0), ..., (s_{t-1}, l_{t-1}))
                    # tuple(一个列表) 时，Python 的做法是：把最外层的方括号 [ ] 直接换成圆括号 ( )，而不是在方括号外面再套一层圆括号. 
                    # 同理, list(一个tuple) 时，直接圆括号 ( ) 换成方括号 [ ]，也就是说, cycle_forward = List[Tuple[int, int]].
                    s_set = {p[0] for p in cycle_forward} # 取出环路中所有学生 s_i，放进一个集合里
                    l_set = {p[1] for p in cycle_forward} # 取出环路中所有实验室 l_i，放进一个集合里
                    if len(s_set) == len(cycle_forward) and len(l_set) == len(cycle_forward):
                        min_idx = min(range(len(cycle_forward)), key=lambda k: cycle_forward[k]) # 找到环里最小的那一对的下标 min_idx
                        # e.g. range(3) 会生成整数序列：0, 1, 2。
                        # cycle_forward[k]: 列表里第 k 号位置的元素.
                        #两个元组怎么比较大小? Python 中的元组比较是按字典序（lexicographical order）进行的。也就是说，Python 会先比较元组的第一个元素，如果第一个元素相等，再比较第二个元素，以此类推。
                        canon = tuple(cycle_forward[min_idx:] + cycle_forward[:min_idx]) # 旋转的“规范化表示”，从最小的那一对开始，形成一个新的元组 canon
                        if canon not in seen_canonical:
                            seen_canonical.add(canon)
                            exposed_rotations.append(list(canon))
                break

            visited_s[curr_s] = len(path_pairs) # 把curr_s加入visited_s字典，记录它在path_pairs中的索引位置
            path_pairs.append((s_prev, l_prev))
            curr_s = s_prev

    return exposed_rotations


def eliminate_rotation_from_M(
    matching: Dict[str, List[List[int]]],
    rotation: List[Tuple[int, int]],
    pref_s: List[List[int]],
    pref_l: List[List[int]],
) -> Dict[str, List[List[int]]]:
    """
    对应论文 Page 49:6 Definition 5 (Elimination of a rotation / 消除旋转):
      \rho^- = {(s_0, l_0), ..., (s_{t-1}, l_{t-1})}        (要断开的旧配对)
      \rho^+ = {(s_1, l_0), (s_2, l_1), ..., (s_0, l_{t-1})} (要建立的新配对，下标对 t 取模)
      M / \rho := (M \setminus \rho^-) \cup \rho^+
    """
    rank_s = [{l: idx for idx, l in enumerate(pref_s[s])} for s in range(len(pref_s))]
    rank_l = [{s: idx for idx, s in enumerate(pref_l[l])} for l in range(len(pref_l))]

    ms = [set(partners) for partners in matching["S"]]
    ml = [set(partners) for partners in matching["L"]]

    t = len(rotation)
    for i in range(t):
        s_i, l_i = rotation[i]
        ms[s_i].remove(l_i)
        ml[l_i].remove(s_i)

    for i in range(t):
        _, l_i = rotation[i]
        s_next, _ = rotation[(i + 1) % t]
        ms[s_next].add(l_i)
        ml[l_i].add(s_next)

    return {
        "S": [sorted(list(ms[s]), key=lambda l: rank_s[s][l]) for s in range(len(pref_s))],
        "L": [sorted(list(ml[l]), key=lambda s: rank_l[l][s]) for l in range(len(pref_l))],
    }


def construct_rotation_digraph_and_chains(
    instance: Dict[str, Any],
) -> Dict[str, Any]:
    """
    对应论文 Page 49:10 Algorithm 2 的第 1-2 行 (Lines 1-2):
      Line 1: Construct the student-optimal stable matching M_0 in I,
              the set R(I) of rotations, and a rotation digraph G = (R(I), A_G);
      Line 2: Construct the chain C(a) for each a \in A and compute \hat{v}_a(\rho_i^a)
              for all i \in {0, 1, ..., k_a};

    【关键加速说明 (Polynomial-Time Construction, Theorem 8 & Lemma 13)】：
      根据论文 Page 49:6 Theorem 8，全集 X = R(I) 是一个闭合集，任何从 M_0 到 M_z 的完整消除序列
      都会【恰好消除 R(I) 中的每一个旋转各一次】(耗时仅 O(|R(I)|) = O(n^2) 步，无需枚举指数级个稳定匹配！)。
      同时，根据 Lemma 13 和 Bansal-Agrawal-Malhotra [2] 的旋转有向图构造：
        1. 同一个体 a 参与的所有旋转构成一条严格偏序链 C(a)，它们在单次消除序列中的先后顺序就是它们在 C(a) 中的顺序；
        2. 若旋转 \rho' 要求某个学生 s 在尝试实验室 l 之前先被 \rho 拒绝或转移，则表现为对应的链间有向边。
    """
    num_s = instance["metadata"]["num_students"]
    num_l = instance["metadata"]["num_labs"]
    utility_type = instance["metadata"]["utility_type"]
    cap_s = instance["capacities"]["S"]
    cap_l = instance["capacities"]["L"]
    pref_s = instance["preferences"]["S"]
    pref_l = instance["preferences"]["L"]

    # Step 1a: 求学生最优稳定匹配 M_0 (Theorem 3, Page 49:5)
    M0 = compute_student_optimal_M0(num_s, num_l, cap_s, cap_l, pref_s, pref_l)

    # Step 1b: 沿着单条消除路径 M_0 -> M_1 -> ... -> M_z 提取全部旋转 R(I) (Theorem 8, Page 49:6)
    # 既然每次消除当前暴露的所有旋转都会严格推进到 M_z，且每个旋转只会出现一次，这里只需 O(|R(I)|) 步！
    rotations_list: List[List[Tuple[int, int]]] = []
    curr_m = copy.deepcopy(M0)

    while True:
        exposed = find_exposed_rotations_in_M(curr_m, num_s, num_l, cap_l, pref_s, pref_l)
        if not exposed:
            break
        for rho in exposed:
            rotations_list.append(rho)
            curr_m = eliminate_rotation_from_M(curr_m, rho, pref_s, pref_l)

    num_rot = len(rotations_list)

    # Step 1c: 构建每个个体的链 C(a) 以及旋转有向图 G = (R(I), A_G) (Lemma 13, Corollary 14 & Theorem 10)
    # 因为 rotations_list 本身就是从 M_0 到 M_z 的合法拓扑消除序列 (\rho_0, \rho_1, ..., \rho_{m-1})，
    # 根据 Lemma 13（同一个体的所有旋转两两可比），对于任意个体 a \in S \cup L，
    # 包含 a 的所有旋转在 rotations_list 中出现的先后顺序，必然就是偏序链 C(a) 的精确顺序！
    chains_s: List[List[int]] = [[] for _ in range(num_s)]
    chains_l: List[List[int]] = [[] for _ in range(num_l)]
    for r_id, rho in enumerate(rotations_list):
        for s_i, l_i in rho:
            chains_s[s_i].append(r_id)
            chains_l[l_i].append(r_id)

    # 构建旋转有向图 G 的反向邻接表 reverse_adj_G (用于 Algorithm 1 Line 11 搜索向下闭包 cl(F)):
    # 规则 1 (链内前驱边, Lemma 13): 在每个个体的链 C(a) = (\rho_1^a \triangleleft \rho_2^a \triangleleft ...) 中，
    #         \rho_k^a \triangleleft \rho_{k+1}^a，因此有向图中有边 \rho_k^a -> \rho_{k+1}^a (反向边 \rho_{k+1}^a -> \rho_k^a)。
    # 规则 2 (跨链触发边, Bansal-Agrawal-Malhotra [2]):
    #         当学生 s 在旋转 \rho' 中从 l_old 转移到新实验室 l_new = \rho'^+(s) 时，
    #         如果 s 在偏好表上位于 l_old 和 l_new 之间的某个实验室 l_mid 之前是因为满员且最差学生比 s 好而拒绝了 s，
    #         或者 l_new 是通过前序旋转 \rho 才暴露给 s 的，我们可以通过记录每个配对 (s, l) 产生/消除的旋转来补齐跨链边。
    reverse_adj_set: List[Set[int]] = [set() for _ in range(num_rot)]

    # 加入所有个体链 C(s) 和 C(l) 的链内前驱边
    for s in range(num_s):
        c_s = chains_s[s]
        for idx in range(len(c_s) - 1):
            reverse_adj_set[c_s[idx + 1]].add(c_s[idx])
    for l in range(num_l):
        c_l = chains_l[l]
        for idx in range(len(c_l) - 1):
            reverse_adj_set[c_l[idx + 1]].add(c_l[idx])

    # 加入跨链前驱边 (Bansal-Agrawal-Malhotra [2] / Eirinakis et al. [5]):
    # 若某个配对 (s, l) 是由旋转 r_add 加入 (\rho^+) 并在后续旋转 r_del 中被移除 (\rho^-)，则 r_add \triangleleft r_del；
    # 若学生 s 在旋转 r_curr 中从 l_minus 降级到 l_plus，而偏好介于 l_minus 和 l_plus 之间的实验室 l_mid
    # 在某个旋转 r_mid 中曾把比 s 更受 l_mid 喜欢的学生换入（从而堵死了 s 去 l_mid 的可能），则 r_mid \triangleleft r_curr。
    added_by_rot: Dict[Tuple[int, int], int] = {}
    rank_s = [{l: idx for idx, l in enumerate(pref_s[s])} for s in range(num_s)]
    rank_l = [{s: idx for idx, s in enumerate(pref_l[l])} for l in range(num_l)]

    for r_id, rho in enumerate(rotations_list):
        t = len(rho)
        for idx in range(t):
            _, l_i = rho[idx]
            s_next, _ = rho[(idx + 1) % t]
            added_by_rot[(s_next, l_i)] = r_id

    for r_id, rho in enumerate(rotations_list):
        t = len(rho)
        for idx in range(t):
            s_i, l_i = rho[idx]
            if (s_i, l_i) in added_by_rot:
                r_prev = added_by_rot[(s_i, l_i)]
                reverse_adj_set[r_id].add(r_prev)
            # 检查 s_i 从 l_i 降级到 l_{i-1} 时跨过的中间实验室 l_mid
            _, l_new = rho[(idx - 1) % t]
            idx_start = rank_s[s_i][l_i]
            idx_end = rank_s[s_i][l_new]
            for pos in range(idx_start + 1, idx_end):
                l_mid = pref_s[s_i][pos]
                for r_mid in chains_l[l_mid]:
                    if r_mid < r_id:
                        reverse_adj_set[r_id].add(r_mid)

    reverse_adj_G: List[List[int]] = [sorted(list(s)) for s in reverse_adj_set]

    # Step 2: 为目标关注集合 A 中的每个个体 a \in A 计算链上效用值 \hat{v}_a(\rho_i^a) (0 <= i <= k_a)
    # 对应论文 Page 49:8 Section 4.2:
    #   "We introduce a dummy element \rho_0^a, and extend the notation \hat{v}_a by setting
    #    \hat{v}_a(\rho_0^a) = v_a(M_0(a)). Thus, if |X \cap C(a)| = i, then v_a(M_X(a)) = \hat{v}_a(\rho_i^a)."
    rot_s_effect: List[Dict[int, Tuple[int, int]]] = [{} for _ in range(num_rot)]
    rot_l_effect: List[Dict[int, Tuple[int, int]]] = [{} for _ in range(num_rot)]
    for r_id, rho in enumerate(rotations_list):
        t = len(rho)
        for idx in range(t):
            s_i, l_i = rho[idx]
            _, l_prev = rho[(idx - 1) % t]
            s_next, _ = rho[(idx + 1) % t]
            rot_s_effect[r_id][s_i] = (l_i, l_prev)
            rot_l_effect[r_id][l_i] = (s_i, s_next)

    target_agents_A: List[Tuple[str, int]] = (
        [("S", s) for s in instance["target_agents"]["S"]]
        + [("L", l) for l in instance["target_agents"]["L"]]
    )
    chains_C: Dict[Tuple[str, int], List[int]] = {}
    v_hat: Dict[Tuple[str, int], List[float]] = {}

    for side, a in target_agents_A:
        c_a = chains_s[a] if side == "S" else chains_l[a]
        chains_C[(side, a)] = c_a
        w_a = {int(k): float(v) for k, v in instance["weights"][side][a].items()}
        curr_partners = set(M0[side][a])

        # i = 0: 虚拟起点 \rho_0^a 的效用值 \hat{v}_a(\rho_0^a) = v_a(M_0(a))
        vals = [round(evaluate_utility_va(list(curr_partners), w_a, utility_type), 10)]

        # i = 1, ..., k_a: 依次沿链 C(a) 消除 \rho_i^a 后的效用值 \hat{v}_a(\rho_i^a)
        for r_id in c_a:
            lose_p, gain_p = (
                rot_s_effect[r_id][a] if side == "S" else rot_l_effect[r_id][a]
            )
            curr_partners.remove(lose_p)
            curr_partners.add(gain_p)
            vals.append(round(evaluate_utility_va(list(curr_partners), w_a, utility_type), 10))

        v_hat[(side, a)] = vals

        # 自动验证论文 Page 49:8 Lemma 15 (单调性引理):
        if side == "S":
            assert all(vals[i] >= vals[i + 1] - 1e-9 for i in range(len(vals) - 1)), (
                f"违反 Lemma 15: 学生 S_{a} 的效用未单调不增: {vals}"
            )
        else:
            assert all(vals[i] <= vals[i + 1] + 1e-9 for i in range(len(vals) - 1)), (
                f"违反 Lemma 15: 实验室 L_{a} 的效用未单调不减: {vals}"
            )

    return {
        "M0": M0,
        "rotations": rotations_list,
        "reverse_adj_G": reverse_adj_G,
        "target_agents_A": target_agents_A,
        "chains_C": chains_C,
        "v_hat": v_hat,
    }


# ==============================================================================
# 模块二：论文 Algorithm 1 — 区间可行性判定子程序 (Page 49:9, Lines 1-14)
# ==============================================================================

def algorithm_1_interval_feasibility(
    reverse_adj_G: List[List[int]],
    target_agents_A: List[Tuple[str, int]],
    chains_C: Dict[Tuple[str, int], List[int]],
    v_hat: Dict[Tuple[str, int], List[float]],
    B_low: float,
    B_high: float,
) -> Optional[Set[int]]:
    """
    ============================================================================
    完全对应论文第 9 页 (Page 49:9) 的 【Algorithm 1: Interval Feasibility】
    ----------------------------------------------------------------------------
    Input  : 旋转有向图 G (由反向邻接表 reverse_adj_G 表示),
             所有关注个体 a \in A 的旋转链 C(a) = (\rho_1^a \triangleleft ... \triangleleft \rho_{k_a}^a),
             链上效用值 \hat{v}_a(\rho_i^a) (0 <= i <= k_a),
             以及当前测试的上下界区间 [B_low, B_high].
    Output : 若存在稳定匹配 M_X 使得所有 a \in A 满足 B_low <= v_a(M_X(a)) <= B_high，
             则返回对应的闭合旋转子集 X \subseteq R(I)；否则返回 None (即伪代码中的 "No").
    ============================================================================
    """
    # --------------------------------------------------------------------------
    # [Page 49:9, Algorithm 1, Line 1]:
    #   F <- \emptyset and D <- \emptyset;   // F: forced rotations (必选旋转); D: disallowed rotations (禁用旋转)
    # --------------------------------------------------------------------------
    F: Set[int] = set()
    D: Set[int] = set()

    # --------------------------------------------------------------------------
    # [Page 49:9, Algorithm 1, Line 2]:
    #   foreach a \in A do
    # --------------------------------------------------------------------------
    for a in target_agents_A:
        c_a = chains_C[a]       # 个体 a 的旋转链 C(a)，长度为 k_a
        k_a = len(c_a)
        vals_a = v_hat[a]       # 长度为 k_a + 1 的列表: [\hat{v}_a(\rho_0^a), ..., \hat{v}_a(\rho_{k_a}^a)]

        # ----------------------------------------------------------------------
        # [Page 49:9, Algorithm 1, Line 3]:
        #   Let I_a = { i \in {0, 1, ..., k_a} | B_low <= \hat{v}_a(\rho_i^a) <= B_high };
        #   (由 Lemma 15 的单调性可知，只要 I_a 非空，它必然是一段连续的整数下标 {\alpha, \alpha+1, ..., \beta})
        # ----------------------------------------------------------------------
        I_a = [
            i for i in range(k_a + 1)
            if (B_low - 1e-9) <= vals_a[i] <= (B_high + 1e-9)
        ]

        # ----------------------------------------------------------------------
        # [Page 49:9, Algorithm 1, Lines 4-5]:
        #   if I_a = \emptyset then
        #       return No;
        # ----------------------------------------------------------------------
        if len(I_a) == 0:
            return None

        # ----------------------------------------------------------------------
        # [Page 49:9, Algorithm 1, Line 6]:
        #   \alpha <- min I_a and \beta <- max I_a;
        # ----------------------------------------------------------------------
        alpha = min(I_a)
        beta = max(I_a)

        # ----------------------------------------------------------------------
        # [Page 49:9, Algorithm 1, Lines 7-8]:
        #   if \alpha > 0 then
        #       F <- F \cup {\rho_\alpha^a};
        #   (注：论文中旋转下标从 1 开始，即 \rho_1^a, ..., \rho_{k_a}^a；
        #    在 Python 列表 c_a 中下标从 0 开始，所以 \rho_\alpha^a 对应 c_a[alpha - 1])
        # ----------------------------------------------------------------------
        if alpha > 0:
            F.add(c_a[alpha - 1])

        # ----------------------------------------------------------------------
        # [Page 49:9, Algorithm 1, Lines 9-10]:
        #   if \beta < k_a then
        #       D <- D \cup {\rho_{\beta+1}^a};
        #   (同理，论文中的 \rho_{\beta+1}^a 对应 Python 列表 c_a[beta])
        # ----------------------------------------------------------------------
        if beta < k_a:
            D.add(c_a[beta])

    # --------------------------------------------------------------------------
    # [Page 49:9, Algorithm 1, Line 11]:
    #   Compute the downward closure cl(F) = { \tau \in R(I) | \tau \trianglelefteq \rho for some \rho \in F }
    #   of F by a search in the reverse direction of the rotation digraph G;
    #   (从集合 F 出发，沿着旋转有向图 G 的反向边做广度优先搜索 BFS，找出所有前驱旋转)
    # --------------------------------------------------------------------------
    cl_F: Set[int] = set(F)
    search_queue = list(F)
    while search_queue:
        rho = search_queue.pop(0)
        for tau in reverse_adj_G[rho]:
            if tau not in cl_F:
                cl_F.add(tau)
                search_queue.append(tau)

    # --------------------------------------------------------------------------
    # [Page 49:9, Algorithm 1, Lines 12-13]:
    #   if cl(F) \cap D != \emptyset then
    #       return No;
    #   (如果必选旋转的向下闭包撞上了禁用旋转集合 D，说明区间不可行，返回 None)
    # --------------------------------------------------------------------------
    if len(cl_F.intersection(D)) > 0:
        return None

    # --------------------------------------------------------------------------
    # [Page 49:9, Algorithm 1, Line 14]:
    #   return cl(F);
    # --------------------------------------------------------------------------
    return cl_F


# ==============================================================================
# 模块三：论文 Algorithm 2 — 最小效用差距主算法 (Page 49:10, Lines 1-14)
# ==============================================================================

def algorithm_2_minimum_utility_gap(
    instance: Dict[str, Any],
    objective: str = "diff",
    precomputed_structures: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    ============================================================================
    完全对应论文第 10 页 (Page 49:10) 的 【Algorithm 2: Main Algorithm】
    ----------------------------------------------------------------------------
    Input  : 实例 I, 目标个体子集 A, 效用函数 {v_a}_{a \in A},
             以及目标函数选择 objective:
               - "diff"  对应差值目标 \Delta_diff(M) = max_{a \in A} v_a(M(a)) - min_{a \in A} v_a(M(a))
               - "ratio" 对应比值目标 \Delta_rat(M)  = max_{a \in A} v_a(M(a)) / min_{a \in A} v_a(M(a))
    Output : 最小化所选目标函数的稳定匹配 M_{X^*} (以及最优目标值 \Delta 和最优闭合集 X^*).
    ============================================================================
    """
    # --------------------------------------------------------------------------
    # [Page 49:10, Algorithm 2, Lines 1-2]:
    #   Line 1: Construct the student-optimal stable matching M_0 in I,
    #           the set R(I) of rotations, and a rotation digraph G = (R(I), A_G);
    #   Line 2: Construct the chain C(a) for each a \in A and compute \hat{v}_a(\rho_i^a)
    #           for all i \in {0, 1, ..., k_a};
    # --------------------------------------------------------------------------
    if precomputed_structures is None:
        structures = construct_rotation_digraph_and_chains(instance)
    else:
        structures = precomputed_structures

    M0 = structures["M0"]
    rotations = structures["rotations"]
    reverse_adj_G = structures["reverse_adj_G"]
    target_agents_A = structures["target_agents_A"]
    chains_C = structures["chains_C"]
    v_hat = structures["v_hat"]

    # --------------------------------------------------------------------------
    # [Page 49:10, Algorithm 2, Line 3]:
    #   Let b_1 < b_2 < ... < b_N be the sorted list of distinct values in
    #   { \hat{v}_a(\rho_i^a) | a \in A, 0 <= i <= k_a };
    #   (收集所有关注个体在链上可能出现的所有效用值，去重后从小到大排序)
    # --------------------------------------------------------------------------
    distinct_values_set: Set[float] = set()
    for a in target_agents_A:
        for val in v_hat[a]:
            distinct_values_set.add(val)

    b_list = sorted(list(distinct_values_set))
    N = len(b_list)

    # 定义论文 Line 10 中的 gap(b_i, b_j) 函数:
    # 差值版为 b_j - b_i；比值版为 b_j / b_i
    def gap(b_low: float, b_high: float) -> float:
        if objective == "diff":
            return b_high - b_low
        elif objective == "ratio":
            return (b_high / b_low) if b_low > 0 else float("inf")
        else:
            raise ValueError(f"未知的 objective 参数: {objective}")

    # --------------------------------------------------------------------------
    # [Page 49:10, Algorithm 2, Line 4]:
    #   \Delta <- +\infty, X^* <- \emptyset, i <- 1, and j <- 1;
    #   (注：伪代码下标从 1 到 N；Python 列表 b_list 下标从 0 到 N-1，
    #    因此这里 i = 0, j = 0 严格对应伪代码中的 i = 1, j = 1)
    # --------------------------------------------------------------------------
    Delta: float = float("inf")
    X_star: Set[int] = set()
    i: int = 0
    j: int = 0

    # --------------------------------------------------------------------------
    # [Page 49:10, Algorithm 2, Line 5]:
    #   while 1 <= i <= j <= N do
    #   (对应 Python 0-indexed 下标: 0 <= i <= j < N)
    # --------------------------------------------------------------------------
    while 0 <= i <= j < N:
        b_i = b_list[i]
        b_j = b_list[j]

        # ----------------------------------------------------------------------
        # [Page 49:10, Algorithm 2, Line 6]:
        #   Execute Algorithm 1 for the interval [b_i, b_j];
        # ----------------------------------------------------------------------
        X = algorithm_1_interval_feasibility(
            reverse_adj_G=reverse_adj_G,
            target_agents_A=target_agents_A,
            chains_C=chains_C,
            v_hat=v_hat,
            B_low=b_i,
            B_high=b_j,
        )

        # ----------------------------------------------------------------------
        # [Page 49:10, Algorithm 2, Lines 7-8]:
        #   if Algorithm 1 returns No then
        #       j <- j + 1;
        #   (当前区间 [b_i, b_j] 太窄、不可行，因此右指针 j 向右移动以扩大区间上界)
        # ----------------------------------------------------------------------
        if X is None:
            j = j + 1

        # ----------------------------------------------------------------------
        # [Page 49:10, Algorithm 2, Lines 9-13]:
        #   else
        #       if gap(b_i, b_j) < \Delta then
        #           Let X be the closed set returned by Algorithm 1;
        #           \Delta <- gap(b_i, b_j) and X^* <- X;
        #       i <- i + 1;
        #   (当前区间 [b_i, b_j] 可行！记录更优的解，然后左指针 i 向右移动以尝试收缩区间下界)
        # ----------------------------------------------------------------------
        else:
            current_gap = gap(b_i, b_j)
            if current_gap < Delta - 1e-9:
                Delta = current_gap
                X_star = X
            i = i + 1

    # --------------------------------------------------------------------------
    # [Page 49:10, Algorithm 2, Line 14]:
    #   return the stable matching M_{X^*} corresponding to X^*;
    #   (根据 Page 49:6 Theorem 8，由于 rotations 列表本身就是按拓扑顺序排列的，
    #    直接按 r_id 从小到大依次消除 X^* 中的旋转，即可唯一还原出最优稳定匹配 M_{X^*})
    # --------------------------------------------------------------------------
    ordered_rotations_to_eliminate = sorted(list(X_star))
    M_X_star = copy.deepcopy(M0)
    for r_id in ordered_rotations_to_eliminate:
        M_X_star = eliminate_rotation_from_M(
            M_X_star,
            rotations[r_id],
            instance["preferences"]["S"],
            instance["preferences"]["L"],
        )

    return {
        "optimal_value_Delta": round(Delta, 8),
        "optimal_closed_set_X_star": ordered_rotations_to_eliminate,
        "optimal_matching_M_X_star": M_X_star,
        "num_rotations": len(rotations),
        "num_distinct_utilities_N": N,
    }


# ==============================================================================
# 模块四：主函数入口 — 读取 `benchmark_instances.json` 并运行 Algorithm 2
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="运行论文 Algorithm 1 & 2 求解 benchmark_instances.json 中的多对多稳定匹配算例"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="benchmark_instances.json",
        help="输入的测试集 JSON 文件路径 (默认: benchmark_instances.json)",
    )
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        suite = json.load(f)

    print("=" * 80)
    print(f"正在运行论文算法 (Algorithm 1 & Algorithm 2) | 测试集共 {len(suite['instances'])} 道题")
    print("=" * 80)

    for idx, inst in enumerate(suite["instances"], 1):
        meta = inst["metadata"]
        structures = construct_rotation_digraph_and_chains(inst)

        # 1. 求解差值最小化版本 (\Delta_diff)
        res_diff = algorithm_2_minimum_utility_gap(
            inst, objective="diff", precomputed_structures=structures
        )
        # 2. 求解比值最小化版本 (\Delta_rat)
        res_ratio = algorithm_2_minimum_utility_gap(
            inst, objective="ratio", precomputed_structures=structures
        )

        print(f"\n[题目 {idx}] {meta['id']} ({meta['num_students']}x{meta['num_labs']}, 效用类型: {meta['utility_type']})")
        print(f"  描述: {meta.get('description', '')}")
        print(f"  旋转偏序集大小 |R(I)| = {res_diff['num_rotations']} 个旋转, 候选效用值个数 N = {res_diff['num_distinct_utilities_N']}")
        print(f"  -> 差值目标 (Delta_diff) 最优值 = {res_diff['optimal_value_Delta']} (消除旋转集合 X* = {res_diff['optimal_closed_set_X_star']})")
        print(f"  -> 比值目标 (Delta_rat)  最优值 = {res_ratio['optimal_value_Delta']} (消除旋转集合 X* = {res_ratio['optimal_closed_set_X_star']})")

        exp_diff = meta.get("expected_opt_diff", None)
        if exp_diff is not None and exp_diff >= 0:
            assert abs(res_diff["optimal_value_Delta"] - exp_diff) < 1e-5, (
                f"Delta_diff 结果不匹配! 算出 {res_diff['optimal_value_Delta']}, 期望 {exp_diff}"
            )
            assert abs(res_ratio["optimal_value_Delta"] - meta["expected_opt_ratio"]) < 1e-5, (
                f"Delta_rat 结果不匹配! 算出 {res_ratio['optimal_value_Delta']}, 期望 {meta['expected_opt_ratio']}"
            )
            print("  [校验通过] 与标准答案 100% 一致！")

    print("\n" + "=" * 80)
    print("全部算例求解与校验完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()