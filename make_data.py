#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
make_data.py — 纯粹的数据集生成脚本 (Pure Dataset Generator)
================================================================================
功能说明 (What this file does):
  这个文件【只负责“出题”】，不包含论文的求解算法。
  它会生成 6 道不同规模、不同特点的“多对多稳定匹配 (Many-to-Many Stable Matching)”测试题，
  并把这些题目保存成 `benchmark_instances.json` 文件，供 `paper_algorithm.py` 读取和求解。

如何运行 (How to run in VS Code):
  1. 直接点击 VS Code 右上角的 ▷ (Run Python File) 按钮；或者
  2. 在终端运行: python3 make_data.py
  运行后会在同一个文件夹下生成 `benchmark_instances.json`。
================================================================================
"""

from __future__ import annotations
import argparse
import json
import random
from typing import Dict, List, Tuple, Any


def build_instance_1_paper_example_20() -> Dict[str, Any]:
    """
    第 1 题：完全复刻论文第 17 页 (Page 49:17) Appendix A 的 Example 20
    - 规模：4 个学生 (s0..s3)，4 个实验室 (l0..l3)，容量 q 全为 1
    - 特点：由两个 2x2 的小构件组成，关注集合 A = S U L（所有人）
    - 已知理论最优解：最小差值 (diff) = 0.0，最小比值 (ratio) = 1.0
    """
    return {
        "metadata": {
            "id": "inst_01_paper_example20_exact",
            "description": "论文 Page 49:17 Example 20 原题 (4x4, 两个 2x2 旋转构件, A = S U L)",
            "num_students": 4,
            "num_labs": 4,
            "utility_type": "total",  # 效用函数类型: total 表示求和
            "expected_opt_diff": 0.0,
            "expected_opt_ratio": 1.0,
        },
        # 每个人的容量 q_a (Section 2, Page 49:4)
        "capacities": {
            "S": [1, 1, 1, 1],
            "L": [1, 1, 1, 1],
        },
        # 严格偏好列表 \succ_a (按最喜欢到最不喜欢排列的对方编号)
        "preferences": {
            "S": [
                [0, 1],  # s0 (即论文中的 s_1): l_1 > l'_1
                [1, 0],  # s1 (即论文中的 s'_1): l'_1 > l_1
                [2, 3],  # s2 (即论文中的 s_2): l_2 > l'_2
                [3, 2],  # s3 (即论文中的 s'_2): l'_2 > l_2
            ],
            "L": [
                [1, 0],  # l0 (即论文中的 l_1): s'_1 > s_1
                [0, 1],  # l1 (即论文中的 l'_1): s_1 > s'_1
                [3, 2],  # l2 (即论文中的 l_2): s'_2 > s_2
                [2, 3],  # l3 (即论文中的 l'_2): s_2 > s'_2
            ],
        },
        # 满足论文 Page 49:4 条件 (*) 的边权 w_a(x) > 0 (越喜欢的对象权重越高)
        # 对应论文 Page 49:17 公式 (5)-(8)
        "weights": {
            "S": [
                {"0": 30.0, "1": 20.0},
                {"1": 30.0, "0": 20.0},
                {"2": 20.0, "3": 10.0},
                {"3": 20.0, "2": 10.0},
            ],
            "L": [
                {"1": 20.0, "0": 10.0},
                {"0": 20.0, "1": 10.0},
                {"3": 30.0, "2": 20.0},
                {"2": 30.0, "3": 20.0},
            ],
        },
        # 我们关心其效用公平性的目标集合 A \subseteq S \cup L (Page 49:4)
        "target_agents": {
            "S": [0, 1, 2, 3],
            "L": [0, 1, 2, 3],
        },
    }


def generate_layered_many_to_many_instance(
    inst_id: str,
    description: str,
    num_gadgets: int,
    gadget_size: int,
    base_capacity: int,
    chain_depth: int,
    target_mode: str,
    utility_type: str,
    seed: int,
    expected_opt_diff: float,
    expected_opt_ratio: float,
) -> Dict[str, Any]:
    """
    通用“多对多 (Many-to-Many)”测试题构造器：
    为什么不用纯随机数生成偏好？
      因为纯随机偏好下，学生最优匹配 M_0 往往直接等于最差匹配 M_z（只有 1 个稳定匹配，0 个旋转），
      那样算法第 1 步就结束了，根本测不到论文里的旋转图和滑动窗口！
    这里采用“分层冲突簇 (Layered Rotation Gadgets)”构造法：
      - 让每个学生和实验室都有容量 q = base_capacity (>= 2，真正的多对多)。
      - 每个人有 (q - 1) 个双方互选的“保底搭档”，外加 (chain_depth + 1) 个“竞争搭档”。
      - 在竞争搭档上，学生和实验室的偏好方向正好相反，从而保证能产生一条长度为 chain_depth 的旋转链！
    """
    rng = random.Random(seed)
    m = gadget_size
    num_s = num_gadgets * m
    num_l = num_gadgets * m

    cap_s = [base_capacity] * num_s
    cap_l = [base_capacity] * num_l

    pref_s: List[List[int]] = [[] for _ in range(num_s)]
    pref_l_core: List[List[int]] = [[] for _ in range(num_l)]
    pref_l_contested: List[List[int]] = [[] for _ in range(num_l)]

    for g in range(num_gadgets):
        base = g * m
        contested_offsets = [0] + [base_capacity + d for d in range(chain_depth)]

        for k in range(m):
            s = base + k
            # 1. 前 (q - 1) 个保底搭档
            core_labs = [base + ((k + c) % m) for c in range(1, base_capacity)]
            # 2. 后 (chain_depth + 1) 个存在偏好冲突的竞争搭档
            contested_labs = [base + ((k + off) % m) for off in contested_offsets]
            pref_s[s] = core_labs + contested_labs

            for l in core_labs:
                pref_l_core[l].append(s)

        for j in range(m):
            l = base + j
            # 实验室对竞争学生的偏好顺序与学生完全相反，从而触发多步旋转消除
            for off in reversed(contested_offsets):
                s_cand = base + ((j - off) % m)
                pref_l_contested[l].append(s_cand)

    pref_l: List[List[int]] = [
        pref_l_core[l] + pref_l_contested[l] for l in range(num_l)
    ]

    # 生成严格递减的正权重 w_a(x) > 0，满足论文 Page 49:4 的一致性条件 (*)
    weights_s: List[Dict[str, float]] = []
    for s in range(num_s):
        g = s // m
        k = s % m
        w_dict: Dict[str, float] = {}
        if g % 2 == 0:
            curr_val = round(95.0 + k * 3.5 + rng.uniform(0.0, 4.0), 2)
            step_size = 14.0
        else:
            curr_val = round(52.0 + k * 2.0 + rng.uniform(0.0, 3.0), 2)
            step_size = 5.5

        for idx, l in enumerate(pref_s[s]):
            w_dict[str(l)] = round(max(4.0, curr_val), 2)
            if idx < base_capacity - 1:
                curr_val -= round(rng.uniform(2.0, 4.0), 2)
            else:
                curr_val -= round(step_size + rng.uniform(0.5, 2.5), 2)
        weights_s.append(w_dict)

    weights_l: List[Dict[str, float]] = []
    for l in range(num_l):
        g = l // m
        j = l % m
        w_dict: Dict[str, float] = {}
        if g % 2 == 0:
            curr_val = round(58.0 + j * 2.5 + rng.uniform(0.0, 3.0), 2)
            step_size = 6.0
        else:
            curr_val = round(92.0 + j * 3.0 + rng.uniform(0.0, 4.0), 2)
            step_size = 13.5

        for idx, s in enumerate(pref_l[l]):
            w_dict[str(s)] = round(max(4.0, curr_val), 2)
            if idx < base_capacity - 1:
                curr_val -= round(rng.uniform(2.0, 4.0), 2)
            else:
                curr_val -= round(step_size + rng.uniform(0.5, 2.5), 2)
        weights_l.append(w_dict)

    # 设置目标关注集合 A
    if target_mode == "L_only":
        target_agents = {"S": [], "L": list(range(num_l))}
    elif target_mode == "S_only":
        target_agents = {"S": list(range(num_s)), "L": []}
    elif target_mode == "both_all":
        target_agents = {"S": list(range(num_s)), "L": list(range(num_l))}
    elif target_mode == "both_subset":
        target_agents = {
            "S": [s for s in range(num_s) if s % 2 == 0],
            "L": [l for l in range(num_l) if l % 2 == 0],
        }
    else:
        raise ValueError(f"Unknown target_mode: {target_mode}")

    return {
        "metadata": {
            "id": inst_id,
            "description": description,
            "num_students": num_s,
            "num_labs": num_l,
            "utility_type": utility_type,
            "expected_opt_diff": expected_opt_diff,
            "expected_opt_ratio": expected_opt_ratio,
        },
        "capacities": {"S": cap_s, "L": cap_l},
        "preferences": {"S": pref_s, "L": pref_l},
        "weights": {"S": weights_s, "L": weights_l},
        "target_agents": target_agents,
    }



def generate_benchmark_suite() -> Dict[str, Any]:
    """生成全套 6 道测试题（从 4x4 到 36x36）"""
    instances = [
        # 第 1 题：论文附录 Example 20 原题 (4x4)
        build_instance_1_paper_example_20(),

        # 第 2 题：微型多对多测试题 (8x8, 容量 q=2, 包含 6 个旋转、25 个稳定匹配)
        generate_layered_many_to_many_instance(
            inst_id="inst_02_many_to_many_chains_n8_q2",
            description="微型多对多算例 (8x8, 容量 q=2, A = S U L, 总和效用, 含 6 个旋转与 25 个稳定匹配)",
            num_gadgets=2,
            gadget_size=4,
            base_capacity=2,
            chain_depth=2,
            target_mode="both_all",
            utility_type="total",
            seed=202,
            expected_opt_diff=-1.0,
            expected_opt_ratio=-1.0,
        ),

        # 第 3 题：单侧目标集测试题 (12x12, 容量 q=2, A = L, 对应论文 Section 5.2 次模函数特例)
        generate_layered_many_to_many_instance(
            inst_id="inst_03_single_side_labs_n12_q2_avg",
            description="单侧目标集算例 (12x12, 容量 q=2, 仅关注实验室 A = L, 均值效用, 对应论文 Section 5.2)",
            num_gadgets=3,
            gadget_size=4,
            base_capacity=2,
            chain_depth=2,
            target_mode="L_only",
            utility_type="average",
            seed=303,
            expected_opt_diff=-1.0,
            expected_opt_ratio=-1.0,
        ),

        # 第 4 题：中型深层旋转链测试题 (18x18, 容量 q=3, A = S U L, 包含 15 个旋转、1000 个稳定匹配)
        generate_layered_many_to_many_instance(
            inst_id="inst_04_mixed_side_deep_chains_n18_q3_total",
            description="中型深层旋转链算例 (18x18, 容量 q=3, A = S U L, 总和效用, 含 15 个旋转与 1000 个稳定匹配)",
            num_gadgets=3,
            gadget_size=6,
            base_capacity=3,
            chain_depth=3,
            target_mode="both_all",
            utility_type="total",
            seed=404,
            expected_opt_diff=-1.0,
            expected_opt_ratio=-1.0,
        ),

        # 第 5 题：部分关注子集测试题 (24x24, 容量 q=3, A 为 S U L 的偶数编号子集, 均值效用)
        generate_layered_many_to_many_instance(
            inst_id="inst_05_partial_target_n24_q3_avg",
            description="部分关注集合算例 (24x24, 容量 q=3, A 为 S U L 的子集, 均值效用, 含 16 个旋转与 4096 个稳定匹配)",
            num_gadgets=4,
            gadget_size=6,
            base_capacity=3,
            chain_depth=2,
            target_mode="both_subset",
            utility_type="average",
            seed=505,
            expected_opt_diff=-1.0,
            expected_opt_ratio=-1.0,
        ),

        # 第 6 题：大型压力测试题 (36x36, 容量 q=3, A = S U L, 包含 24 个旋转)
        generate_layered_many_to_many_instance(
            inst_id="inst_06_large_stress_n36_q3_total",
            description="大型多对多压测算例 (36x36, 容量 q=3, A = S U L, 总和效用, 含 24 个旋转)",
            num_gadgets=6,
            gadget_size=6,
            base_capacity=3,
            chain_depth=2,
            target_mode="both_all",
            utility_type="total",
            seed=606,
            expected_opt_diff=161.68,
            expected_opt_ratio=2.07657478,
        ),
        build_instance_7_asymmetric_students_labs(),
    ]

    return {
        "benchmark_suite": "Stable Matchings with Minimum Utility Gap (ISAAC 2026) - Benchmark Dataset",
        "num_instances": len(instances),
        "instances": instances,
    }

def build_instance_7_asymmetric_students_labs() -> Dict[str, Any]:
    """
    第 7 题：非对称多对多算例 (|S| = 12, |L| = 6, 容量 q_S = 2, q_L = 4)
    - 由 2 个 (6学生 x 3实验室) 的冲突簇组成，学生与实验室偏好相反，保证存在多个旋转
    - 关注集合 A = S U L，总和效用
    """
    num_gadgets = 2
    s_per_g, l_per_g = 6, 3
    num_s, num_l = num_gadgets * s_per_g, num_gadgets * l_per_g
    cap_s = [2] * num_s
    cap_l = [4] * num_l

    pref_s: List[List[int]] = []
    pref_l: List[List[int]] = []
    weights_s: List[Dict[str, float]] = []
    weights_l: List[Dict[str, float]] = []

    for g in range(num_gadgets):
        s_base = g * s_per_g
        l_base = g * l_per_g

        # 每个学生对本簇内的 3 个实验室循环排序
        for k in range(s_per_g):
            p_s = [l_base + ((k + offset) % l_per_g) for offset in range(l_per_g)]
            pref_s.append(p_s)
            base_w = 90.0 + g * 5.0 + k * 1.5
            weights_s.append({
                str(l_id): round(base_w - idx * 25.0, 2)
                for idx, l_id in enumerate(p_s)
            })

        # 每个实验室对本簇内的 6 个学生按与学生相反的优先级排序（最不偏好该实验室的学生排最前）
        for j in range(l_per_g):
            tier1 = [s_base + ((j + 1) % l_per_g), s_base + ((j + 1) % l_per_g) + 3]
            tier2 = [s_base + ((j + 2) % l_per_g), s_base + ((j + 2) % l_per_g) + 3]
            tier3 = [s_base + j, s_base + j + 3]
            p_l = tier1 + tier2 + tier3
            pref_l.append(p_l)
            base_w = 95.0 - g * 4.0 + j * 2.0
            weights_l.append({
                str(s_id): round(base_w - idx * 12.0, 2)
                for idx, s_id in enumerate(p_l)
            })

    return {
        "metadata": {
            "id": "inst_07_asymmetric_s12_l6_q2_q4",
            "description": "非对称多对多算例 (12学生 x 6实验室, 容量 q_S=2, q_L=4, A = S U L, 总和效用)",
            "num_students": num_s,
            "num_labs": num_l,
            "utility_type": "total",
            "expected_opt_diff": -1.0,
            "expected_opt_ratio": -1.0,
        },
        "capacities": {"S": cap_s, "L": cap_l},
        "preferences": {"S": pref_s, "L": pref_l},
        "weights": {"S": weights_s, "L": weights_l},
        "target_agents": {
            "S": list(range(num_s)),
            "L": list(range(num_l)),
        },
    }

# ==============================================================================
# 独立暴力求解器 (Independent Brute-Force Ground-Truth Solver)
# 在生成数据集时离线穷举全部稳定匹配，为中小型算例自动计算并写入真实的全局最优解
# ==============================================================================

def _brute_force_ground_truth(
    inst: Dict[str, Any],
    max_matchings: int = 5000,
) -> Tuple[int, float, float] | None:
    """
    独立枚举当前算例的所有稳定匹配，返回 (稳定匹配总数, 真实最优 diff, 真实最优 ratio)。
    若稳定匹配总数超过 max_matchings，则返回 None 自动跳过。
    """
    num_s = inst["metadata"]["num_students"]
    num_l = inst["metadata"]["num_labs"]
    utility_type = inst["metadata"]["utility_type"]
    cap_s = inst["capacities"]["S"]
    cap_l = inst["capacities"]["L"]
    pref_s = inst["preferences"]["S"]
    pref_l = inst["preferences"]["L"]

    rank_s = [{l: i for i, l in enumerate(pref_s[s])} for s in range(num_s)]
    rank_l = [{s: i for i, s in enumerate(pref_l[l])} for l in range(num_l)]

    # 1. Gale-Shapley 求学生最优稳定匹配 M_0
    next_idx = [0] * num_s
    ms = [set() for _ in range(num_s)]
    ml = [set() for _ in range(num_l)]
    q = [s for s in range(num_s) if cap_s[s] > 0 and pref_s[s]]
    while q:
        s = q.pop(0)
        while len(ms[s]) < cap_s[s] and next_idx[s] < len(pref_s[s]):
            l = pref_s[s][next_idx[s]]
            next_idx[s] += 1
            if s not in rank_l[l]:
                continue
            if len(ml[l]) < cap_l[l]:
                ml[l].add(s)
                ms[s].add(l)
            else:
                worst = max(ml[l], key=lambda x: rank_l[l][x])
                if rank_l[l][s] < rank_l[l][worst]:
                    ml[l].remove(worst)
                    ms[worst].remove(l)
                    ml[l].add(s)
                    ms[s].add(l)
                    if len(ms[worst]) < cap_s[worst] and next_idx[worst] < len(pref_s[worst]) and worst not in q:
                        q.append(worst)

    m0_s = [sorted(ms[s], key=lambda l: rank_s[s][l]) for s in range(num_s)]
    m0_l = [sorted(ml[l], key=lambda s: rank_l[l][s]) for l in range(num_l)]

    # 2. 定义直接计算效用差与比值的辅助函数
    weights_s = [{int(k): float(v) for k, v in d.items()} for d in inst["weights"]["S"]]
    weights_l = [{int(k): float(v) for k, v in d.items()} for d in inst["weights"]["L"]]
    target_s = inst["target_agents"]["S"]
    target_l = inst["target_agents"]["L"]

    def eval_gaps(cur_s: List[List[int]], cur_l: List[List[int]]) -> Tuple[float, float]:
        vals: List[float] = []
        for s in target_s:
            tot = sum(weights_s[s][l] for l in cur_s[s])
            vals.append(0.0 if not cur_s[s] else (tot if utility_type == "total" else tot / len(cur_s[s])))
        for l in target_l:
            tot = sum(weights_l[l][s] for s in cur_l[l])
            vals.append(0.0 if not cur_l[l] else (tot if utility_type == "total" else tot / len(cur_l[l])))
        vmax, vmin = max(vals), min(vals)
        return (vmax - vmin, (vmax / vmin) if vmin > 0 else float("inf"))

    # 3. BFS 穷举稳定匹配格中的全部稳定匹配
    start_key = tuple(tuple(p) for p in m0_s)
    visited = {start_key}
    queue = [(m0_s, m0_l)]
    best_diff, best_ratio = float("inf"), float("inf")

    while queue:
        cur_s, cur_l = queue.pop(0)
        d_val, r_val = eval_gaps(cur_s, cur_l)
        if d_val < best_diff:
            best_diff = d_val
        if r_val < best_ratio:
            best_ratio = r_val

        # 寻找当前匹配中所有暴露的旋转
        ms_set = [set(p) for p in cur_s]
        ml_set = [set(p) for p in cur_l]
        worst_in_l = {l: max(ml_set[l], key=lambda s: rank_l[l][s]) for l in range(num_l) if len(ml_set[l]) == cap_l[l] > 0}
        best_willing = {}
        for s in range(num_s):
            for l in pref_s[s]:
                if l in ms_set[s] or s not in rank_l[l]:
                    continue
                if len(ml_set[l]) < cap_l[l] or (l in worst_in_l and rank_l[l][s] < rank_l[l][worst_in_l[l]]):
                    best_willing[s] = l
                    break

        seen_rot = set()
        for start_s in range(num_s):
            path, vis_s, curr = [], {}, start_s
            while curr in best_willing and best_willing[curr] in worst_in_l:
                l_prev = best_willing[curr]
                s_prev = worst_in_l[l_prev]
                if curr in vis_s:
                    cyc = list(reversed(path[vis_s[curr]:]))
                    if len(cyc) >= 2 and len({p[0] for p in cyc}) == len(cyc) and len({p[1] for p in cyc}) == len(cyc):
                        mi = min(range(len(cyc)), key=lambda k: cyc[k])
                        canon = tuple(cyc[mi:] + cyc[:mi])
                        if canon not in seen_rot:
                            seen_rot.add(canon)
                            # 消除旋转得到下一个稳定匹配
                            ns = [set(p) for p in cur_s]
                            nl = [set(p) for p in cur_l]
                            t = len(canon)
                            for i in range(t):
                                ns[canon[i][0]].remove(canon[i][1])
                                nl[canon[i][1]].remove(canon[i][0])
                            for i in range(t):
                                s_nxt, l_cur = canon[(i + 1) % t][0], canon[i][1]
                                ns[s_nxt].add(l_cur)
                                nl[l_cur].add(s_nxt)
                            nxt_s = [sorted(ns[s], key=lambda l: rank_s[s][l]) for s in range(num_s)]
                            nxt_key = tuple(tuple(p) for p in nxt_s)
                            if nxt_key not in visited:
                                visited.add(nxt_key)
                                if len(visited) > max_matchings:
                                    return None
                                nxt_l = [sorted(nl[l], key=lambda s: rank_l[l][s]) for l in range(num_l)]
                                queue.append((nxt_s, nxt_l))
                    break
                vis_s[curr] = len(path)
                path.append((s_prev, l_prev))
                curr = s_prev

    return (len(visited), round(best_diff, 8), round(best_ratio, 8))

def main() -> None:
    parser = argparse.ArgumentParser(description="生成多对多稳定匹配测试集 JSON 文件")
    parser.add_argument(
        "--output",
        type=str,
        default="benchmark_instances.json",
        help="输出的 JSON 文件名 (默认: benchmark_instances.json)",
    )
    parser.add_argument(
        "--custom-gadgets",
        type=int,
        default=None,
        help="可选：输入正整数 G，额外生成一道 (6*G) x (6*G) 规模的自定义大算例",
    )
    args = parser.parse_args()

    if args.custom_gadgets is not None:
        g = max(1, args.custom_gadgets)
        inst = generate_layered_many_to_many_instance(
            inst_id=f"custom_g{g}_n{g*6}_q3",
            description=f"自定义生成的大规模多对多算例 ({g*6}x{g*6}, 容量 q=3)",
            num_gadgets=g,
            gadget_size=6,
            base_capacity=3,
            chain_depth=2,
            target_mode="both_all",
            utility_type="total",
            seed=42,
            expected_opt_diff=-1.0,
            expected_opt_ratio=-1.0,
        )
        suite = {"benchmark_suite": "Custom Instance", "num_instances": 1, "instances": [inst]}
    else:
        suite = generate_benchmark_suite()

    for inst in suite["instances"]:
        meta = inst["metadata"]
        bf = _brute_force_ground_truth(inst, max_matchings=5000)
        if bf is not None:
            num_m, opt_diff, opt_ratio = bf
            meta["expected_opt_diff"] = opt_diff
            meta["expected_opt_ratio"] = opt_ratio
            meta["ground_truth_verified_by"] = f"brute_force ({num_m} stable matchings)"
        else:
            meta["ground_truth_verified_by"] = "skipped (>5000 stable matchings)"

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(suite, f, indent=2, ensure_ascii=False)

    print(f"[make_data.py] 成功生成 {len(suite['instances'])} 道测试题，已保存至: {args.output}")
    for idx, inst in enumerate(suite["instances"], 1):
        meta = inst["metadata"]
        print(f"  题目 {idx}: {meta['id']} ({meta['num_students']}x{meta['num_labs']}) — {meta['description']}")


if __name__ == "__main__":
    main()