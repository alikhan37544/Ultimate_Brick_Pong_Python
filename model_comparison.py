"""
Tournament System for Comparing Multiple RL Models
Runs round-robin tournaments and generates comprehensive comparison reports
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from stable_baselines3 import PPO, DQN, A2C
from rl_environment import BrickPongEnv
from tqdm import tqdm


def load_model(path):
    """Load a model from path"""
    if 'ppo' in path.lower():
        return PPO.load(path), "PPO"
    elif 'dqn' in path.lower():
        return DQN.load(path), "DQN"
    elif 'a2c' in path.lower():
        return A2C.load(path), "A2C"
    else:
        # Try each
        for Model, name in [(PPO, "PPO"), (DQN, "DQN"), (A2C, "A2C")]:
            try:
                return Model.load(path), name
            except:
                continue
        raise ValueError(f"Could not load model from {path}")


def evaluate_matchup(model1, model2, num_episodes=10, max_steps=3000):
    """
    Evaluate two models playing against each other
    
    Returns:
        dict: Statistics about the matchup
    """
    env1 = BrickPongEnv(render_mode=None, max_steps=max_steps, player_type='bottom')
    env2 = BrickPongEnv(render_mode=None, max_steps=max_steps, player_type='top')
    
    results = {
        'model1_wins': 0,
        'model2_wins': 0,
        'ties': 0,
        'model1_rewards': [],
        'model2_rewards': [],
        'model1_scores': [],
        'model2_scores': [],
        'model1_bricks': [],
        'model2_bricks': [],
        'episode_lengths': []
    }
    
    for episode in range(num_episodes):
        obs1, _ = env1.reset()
        obs2, _ = env2.reset()
        
        # Sync environments
        env2.bricks = env1.bricks
        env2.balls = env1.balls
        
        done1 = done2 = False
        ep_reward1 = ep_reward2 = 0
        steps = 0
        
        while not (done1 or done2) and steps < max_steps:
            action1, _ = model1.predict(obs1, deterministic=True)
            action2, _ = model2.predict(obs2, deterministic=True)
            
            obs1, reward1, term1, trunc1, info1 = env1.step(action1)
            obs2, reward2, term2, trunc2, info2 = env2.step(action2)
            
            ep_reward1 += reward1
            ep_reward2 += reward2
            
            done1 = term1 or trunc1
            done2 = term2 or trunc2
            steps += 1
        
        # Record results
        results['model1_rewards'].append(ep_reward1)
        results['model2_rewards'].append(ep_reward2)
        results['model1_scores'].append(info1.get('score', 0))
        results['model2_scores'].append(info2.get('score', 0))
        results['model1_bricks'].append(info1.get('bricks_destroyed', 0))
        results['model2_bricks'].append(info2.get('bricks_destroyed', 0))
        results['episode_lengths'].append(steps)
        
        # Determine winner
        if ep_reward1 > ep_reward2:
            results['model1_wins'] += 1
        elif ep_reward2 > ep_reward1:
            results['model2_wins'] += 1
        else:
            results['ties'] += 1
    
    env1.close()
    env2.close()
    
    return results


def run_tournament(model_paths, num_episodes_per_matchup=10):
    """
    Run round-robin tournament between all models
    
    Args:
        model_paths: dict mapping model names to file paths
        num_episodes_per_matchup: Number of games per matchup
        
    Returns:
        DataFrame with tournament results
    """
    print("\n" + "="*60)
    print("🏆 RUNNING TOURNAMENT")
    print("="*60)
    
    # Load all models
    models = {}
    for name, path in model_paths.items():
        print(f"📦 Loading {name}...")
        model, algo = load_model(path)
        models[name] = (model, algo)
    
    print(f"\n✓ Loaded {len(models)} models")
    
    # Tournament matrix
    model_names = list(models.keys())
    n_models = len(model_names)
    
    # Results matrix: rows play as model1, cols play as model2
    win_matrix = np.zeros((n_models, n_models))
    avg_reward_matrix = np.zeros((n_models, n_models))
    avg_score_matrix = np.zeros((n_models, n_models))
    
    # Detailed results
    all_results = []
    
    # Run all matchups
    total_matchups = n_models * (n_models - 1) // 2
    pbar = tqdm(total=total_matchups, desc="Tournament Progress")
    
    for i, name1 in enumerate(model_names):
        for j, name2 in enumerate(model_names):
            if i >= j:  # Skip diagonal and already played matchups
                continue
            
            print(f"\n⚔️  {name1} vs {name2}")
            
            model1, _ = models[name1]
            model2, _ = models[name2]
            
            # Run matchup
            results = evaluate_matchup(model1, model2, num_episodes_per_matchup)
            
            # Update matrices
            win_rate_1 = results['model1_wins'] / num_episodes_per_matchup
            win_rate_2 = results['model2_wins'] / num_episodes_per_matchup
            
            win_matrix[i, j] = win_rate_1
            win_matrix[j, i] = win_rate_2
            
            avg_reward_matrix[i, j] = np.mean(results['model1_rewards'])
            avg_reward_matrix[j, i] = np.mean(results['model2_rewards'])
            
            avg_score_matrix[i, j] = np.mean(results['model1_scores'])
            avg_score_matrix[j, i] = np.mean(results['model2_scores'])
            
            # Store detailed results
            all_results.append({
                'model1': name1,
                'model2': name2,
                'model1_wins': results['model1_wins'],
                'model2_wins': results['model2_wins'],
                'ties': results['ties'],
                'model1_avg_reward': np.mean(results['model1_rewards']),
                'model2_avg_reward': np.mean(results['model2_rewards']),
                'model1_avg_score': np.mean(results['model1_scores']),
                'model2_avg_score': np.mean(results['model2_scores']),
            })
            
            print(f"   Result: {name1} {results['model1_wins']}-{results['model2_wins']} {name2}")
            
            pbar.update(1)
    
    pbar.close()
    
    # Create results DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Calculate overall standings
    total_wins = win_matrix.sum(axis=1)
    avg_rewards = avg_reward_matrix.mean(axis=1)
    avg_scores = avg_score_matrix.mean(axis=1)
    
    standings = pd.DataFrame({
        'Model': model_names,
        'Algorithm': [models[name][1] for name in model_names],
        'Win Rate': total_wins / (n_models - 1),
        'Avg Reward': avg_rewards,
        'Avg Score': avg_scores
    })
    standings = standings.sort_values('Win Rate', ascending=False)
    
    return results_df, standings, win_matrix, model_names


def plot_tournament_results(standings, win_matrix, model_names, save_dir='tournament_results'):
    """Generate visualization plots for tournament results"""
    os.makedirs(save_dir, exist_ok=True)
    
    # Set style
    sns.set_style("darkgrid")
    
    # Figure 1: Standings bar chart
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Win rates
    axes[0, 0].barh(standings['Model'], standings['Win Rate'], color='steelblue')
    axes[0, 0].set_xlabel('Win Rate')
    axes[0, 0].set_title('Model Win Rates', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlim(0, 1)
    for i, v in enumerate(standings['Win Rate']):
        axes[0, 0].text(v + 0.02, i, f'{v:.2%}', va='center')
    
    # Average rewards
    axes[0, 1].barh(standings['Model'], standings['Avg Reward'], color='coral')
    axes[0, 1].set_xlabel('Average Reward')
    axes[0, 1].set_title('Average Rewards', fontsize=14, fontweight='bold')
    for i, v in enumerate(standings['Avg Reward']):
        axes[0, 1].text(v + 5, i, f'{v:.1f}', va='center')
    
    # Average scores
    axes[1, 0].barh(standings['Model'], standings['Avg Score'], color='lightgreen')
    axes[1, 0].set_xlabel('Average Score')
    axes[1, 0].set_title('Average Scores', fontsize=14, fontweight='bold')
    for i, v in enumerate(standings['Avg Score']):
        axes[1, 0].text(v + 5, i, f'{v:.1f}', va='center')
    
    # Head-to-head heatmap
    sns.heatmap(win_matrix, annot=True, fmt='.2f', cmap='RdYlGn', 
                xticklabels=model_names, yticklabels=model_names,
                ax=axes[1, 1], cbar_kws={'label': 'Win Rate'})
    axes[1, 1].set_title('Head-to-Head Win Rates', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Opponent')
    axes[1, 1].set_ylabel('Model')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'tournament_summary.png'), dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {os.path.join(save_dir, 'tournament_summary.png')}")
    
    # Figure 2: Radar plot of strengths
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    categories = ['Win Rate', 'Avg Reward', 'Avg Score']
    N = len(categories)
    
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    
    for idx, row in standings.iterrows():
        values = [
            row['Win Rate'],
            row['Avg Reward'] / standings['Avg Reward'].max(),
            row['Avg Score'] / standings['Avg Score'].max()
        ]
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label=row['Model'])
        ax.fill(angles, values, alpha=0.15)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1)
    ax.set_title('Model Strengths Comparison', size=16, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'strengths_radar.png'), dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {os.path.join(save_dir, 'strengths_radar.png')}")
    
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run tournament between trained models')
    parser.add_argument('--models-dir', type=str, default='trained_models',
                       help='Directory containing trained models')
    parser.add_argument('--episodes', type=int, default=10,
                       help='Episodes per matchup')
    parser.add_argument('--save-dir', type=str, default='tournament_results',
                       help='Directory to save results')
    
    args = parser.parse_args()
    
    # Find all models
    model_paths = {}
    for algo in ['ppo', 'dqn', 'a2c']:
        best_path = os.path.join(args.models_dir, algo, 'best_model.zip')
        final_path = os.path.join(args.models_dir, algo, f'{algo}_final.zip')
        
        if os.path.exists(best_path):
            model_paths[f'{algo.upper()}_best'] = best_path
        if os.path.exists(final_path):
            model_paths[f'{algo.upper()}_final'] = final_path
    
    if not model_paths:
        print("❌ No models found! Please train models first.")
        print(f"   Looking in: {args.models_dir}")
        exit(1)
    
    print(f"\n📋 Found {len(model_paths)} models:")
    for name, path in model_paths.items():
        print(f"   • {name}: {path}")
    
    # Run tournament
    results_df, standings, win_matrix, model_names = run_tournament(
        model_paths, args.episodes
    )
    
    # Print results
    print("\n" + "="*60)
    print("🏆 TOURNAMENT RESULTS")
    print("="*60)
    print("\nStandings:")
    print(standings.to_string(index=False))
    
    # Save results
    os.makedirs(args.save_dir, exist_ok=True)
    results_df.to_csv(os.path.join(args.save_dir, 'detailed_results.csv'), index=False)
    standings.to_csv(os.path.join(args.save_dir, 'standings.csv'), index=False)
    
    print(f"\n💾 Results saved to: {args.save_dir}")
    
    # Generate visualizations
    print("\n📊 Generating visualizations...")
    plot_tournament_results(standings, win_matrix, model_names, args.save_dir)
    
    print("\n✨ Tournament complete!")
