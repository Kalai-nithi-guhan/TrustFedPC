"""
Plotting Script for TrustFedPC Experimental Results
Generates 3 comparison plots from existing JSON results in results/
"""

import os
import json
import matplotlib.pyplot as plt
import numpy as np

def load_json(filepath):
    if not os.path.exists(filepath):
        return None
    with open(filepath, 'r') as f:
        return json.load(f)

def get_final_round_acc(data, target_round=10):
    if data is None:
        return None
    if isinstance(data, list):
        for r in data:
            if r.get('round') == target_round:
                return r['acc']
        if len(data) >= target_round:
            return data[target_round - 1]['acc']
        return data[-1]['acc']
    elif isinstance(data, dict):
        if 'history' in data:
            for r in data['history']:
                if r.get('round') == target_round:
                    return r['acc']
            if len(data['history']) >= target_round:
                return data['history'][target_round - 1]['acc']
            return data['history'][-1]['acc']
        elif 'final_round_metrics' in data:
            return data['final_round_metrics']['acc']
    return None

def compute_reassignment_rates(data):
    rates = []
    prev_assignments = None
    
    if isinstance(data, dict) and 'history' in data:
        items = data['history']
    elif isinstance(data, list):
        items = data
    else:
        return []

    for r in items:
        if 'cluster_reassignment_rate' in r:
            rates.append(r['cluster_reassignment_rate'])
        elif 'cluster_assignments' in r:
            curr = r['cluster_assignments']
            if prev_assignments is None:
                rates.append(0.0)
            else:
                changed = sum(1 for a, b in zip(prev_assignments, curr) if a != b)
                rates.append(changed / len(curr))
            prev_assignments = curr
        else:
            rates.append(0.0)
    return rates

def plot_accuracy_vs_attack():
    """
    Plot (a): Accuracy vs Malicious Fraction (m=0.0, 0.1, 0.2, 0.3)
    Methods: Plain FedAvg, FedPC, TrustFedPC-Final (Part C)
    """
    m_values = [0.0, 0.1, 0.2, 0.3]
    
    # TrustFedPC-Final (Part C / v3)
    tf_files = [
        'results/trustfedpc_none_m0.0_stable.json',
        'results/trustfedpc_labelflip_m0.1_v3.json',
        'results/trustfedpc_labelflip_m0.2_v3.json',
        'results/trustfedpc_labelflip_m0.3_v3.json'
    ]
    tf_accs = [get_final_round_acc(load_json(f)) * 100 for f in tf_files]
    
    # FedPC (Contrastive)
    fedpc_files = [
        'results/fedpc_none_m0.0_contrastive.json',
        'results/fedpc_labelflip_m0.1.json',
        'results/fedpc_labelflip_m0.2.json',
        'results/fedpc_labelflip_m0.3.json'
    ]
    fedpc_accs = [get_final_round_acc(load_json(f)) * 100 for f in fedpc_files]
    
    # Plain FedAvg
    # m=0.0 and m=0.1 have JSON files. m=0.2 and m=0.3 are referenced from project documentation (~58.40%, ~42.10%).
    fedavg_json_m0 = get_final_round_acc(load_json('results/fedavg_none_m0.0_final.json') or load_json('results/fedavg_clean.json')) * 100
    fedavg_json_m1 = get_final_round_acc(load_json('results/fedavg_labelflip_m0.1_final.json')) * 100
    
    fedavg_accs_exact = [fedavg_json_m0, fedavg_json_m1, None, None]
    fedavg_accs_all = [fedavg_json_m0, fedavg_json_m1, 58.40, 42.10] # reference values for m=0.2, 0.3

    plt.figure(figsize=(8, 5.5))
    
    # Plot FedAvg
    plt.plot([0.0, 0.1], [fedavg_accs_exact[0], fedavg_accs_exact[1]], 's-', color='#1f77b4', linewidth=2, label='Plain FedAvg (JSON Logged)')
    plt.plot([0.1, 0.2, 0.3], [fedavg_accs_all[1], fedavg_accs_all[2], fedavg_accs_all[3]], 's--', color='#1f77b4', alpha=0.6, markerfacecolor='none', label='Plain FedAvg (Doc Baseline ~58.4%, ~42.1%)')
    
    # Plot FedPC
    plt.plot(m_values, fedpc_accs, 'o-', color='#ff7f0e', linewidth=2, label='Plain FedPC')
    
    # Plot TrustFedPC-Final
    plt.plot(m_values, tf_accs, '^-', color='#2ca02c', linewidth=2.5, label='TrustFedPC-Final (Part C)')
    
    # Annotate values
    for x, y in zip(m_values, tf_accs):
        plt.annotate(f'{y:.1f}%', (x, y), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=9, color='#2ca02c', weight='bold')
    for x, y in zip(m_values, fedpc_accs):
        plt.annotate(f'{y:.1f}%', (x, y), textcoords="offset points", xytext=(0, -14), ha='center', fontsize=9, color='#ff7f0e')
    for x, y in zip([0.0, 0.1], [fedavg_accs_exact[0], fedavg_accs_exact[1]]):
        plt.annotate(f'{y:.1f}%', (x, y), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=9, color='#1f77b4')

    plt.title('Final Round (Round 10) Test Accuracy vs Malicious Fraction ($m$)', fontsize=12, fontweight='bold', pad=12)
    plt.xlabel('Malicious Client Fraction ($m$)', fontsize=11)
    plt.ylabel('Test Accuracy (%)', fontsize=11)
    plt.xticks(m_values, ['0.0 (Clean)', '0.1 (10%)', '0.2 (20%)', '0.3 (30%)'])
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='lower left', framealpha=0.9)
    plt.tight_layout()
    
    out_path = 'results/plot_accuracy_vs_attack.png'
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[Generated] {out_path}")


def plot_trust_trajectory():
    """
    Plot (b): Trust Score over Rounds (1-10) for TrustFedPC-Final at m=0.1
    Separate lines for Malicious Client (Client 8) vs Mean of Honest Clients
    """
    data = load_json('results/trustfedpc_labelflip_m0.1_v3.json')
    if data is None or 'history' not in data:
        print("[Error] results/trustfedpc_labelflip_m0.1_v3.json not found or missing history.")
        return
    
    rounds = []
    c8_trust = []
    honest_mean_trust = []
    
    for r in data['history']:
        rnd = r['round']
        rounds.append(rnd)
        ts = r['trust_scores']
        c8_val = ts[8]
        honest_vals = [ts[i] for i in range(len(ts)) if i != 8]
        honest_mean = sum(honest_vals) / len(honest_vals)
        
        c8_trust.append(c8_val)
        honest_mean_trust.append(honest_mean)
        
    plt.figure(figsize=(8, 5.5))
    plt.plot(rounds, honest_mean_trust, 'o-', color='#2ca02c', linewidth=2.5, label='Honest Clients (Mean, $N=9$)')
    plt.plot(rounds, c8_trust, 's--', color='#d62728', linewidth=2.5, label='Malicious Client 8 (Attacker, $m=0.1$)')
    
    # Annotate drop
    plt.axvline(x=4, color='gray', linestyle=':', alpha=0.7)
    plt.text(4.1, 0.81, 'Rapid Trust Penalty Triggered', fontsize=8.5, color='#d62728', style='italic')

    plt.title('Trust Score Trajectory over Rounds — TrustFedPC-Final ($m=0.1$)', fontsize=12, fontweight='bold', pad=12)
    plt.xlabel('Federated Round', fontsize=11)
    plt.ylabel('Trust Score $T_i$', fontsize=11)
    plt.xticks(rounds)
    plt.ylim(0.70, 1.02)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='lower left', framealpha=0.9)
    plt.tight_layout()
    
    out_path = 'results/plot_trust_trajectory_m0.1.png'
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[Generated] {out_path}")


def plot_cluster_stability():
    """
    Plot (c): Cluster Reassignment Rate per Round (Before vs After Task 4 Warm-Start Fix)
    """
    pre_fix_data = load_json('results/trustfedpc_none_m0.0.json')
    post_fix_data = load_json('results/trustfedpc_none_m0.0_stable.json')
    
    pre_rates = compute_reassignment_rates(pre_fix_data)
    post_rates = compute_reassignment_rates(post_fix_data)
    
    rounds = list(range(1, 11))
    
    # Ensure length 10
    pre_rates = (pre_rates + [0.0] * 10)[:10]
    post_rates = (post_rates + [0.0] * 10)[:10]
    
    x = np.arange(len(rounds))
    width = 0.38
    
    plt.figure(figsize=(9, 5.5))
    rects1 = plt.bar(x - width/2, [r * 100 for r in pre_rates], width, label='Before Warm-Start Fix (Task 3)', color='#e377c2', alpha=0.85)
    rects2 = plt.bar(x + width/2, [r * 100 for r in post_rates], width, label='After Warm-Start Fix (Task 4 Stable)', color='#1f77b4', alpha=0.85)
    
    plt.title('Cluster Reassignment Rate per Round (Cluster Stability Analysis)', fontsize=12, fontweight='bold', pad=12)
    plt.xlabel('Federated Round', fontsize=11)
    plt.ylabel('Client Cluster Reassignment Rate (%)', fontsize=11)
    plt.xticks(x, [f'R{r}' for r in rounds])
    plt.ylim(0, 100)
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)
    plt.legend(loc='upper right', framealpha=0.9)
    plt.tight_layout()
    
    out_path = 'results/plot_cluster_stability.png'
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[Generated] {out_path}")


if __name__ == '__main__':
    plot_accuracy_vs_attack()
    plot_trust_trajectory()
    plot_cluster_stability()
