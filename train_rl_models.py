"""
Train Multiple RL Models for Brick Pong
Trains PPO, DQN, and A2C models with live visualization and logging
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import torch
from stable_baselines3 import PPO, DQN, A2C
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
import gymnasium as gym
from datetime import datetime

from rl_environment import BrickPongEnv
from custom_networks import BrickPongFeatureExtractor


# Hyperparameters for each algorithm
HYPERPARAMS = {
    'ppo': {
        'learning_rate': 3e-4,
        'n_steps': 2048,
        'batch_size': 64,
        'n_epochs': 10,
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'clip_range': 0.2,
        'ent_coef': 0.01,
    },
    'dqn': {
        'learning_rate': 1e-4,
        'buffer_size': 100000,
        'learning_starts': 1000,
        'batch_size': 32,
        'gamma': 0.99,
        'train_freq': 4,
        'target_update_interval': 1000,
        'exploration_fraction': 0.3,
        'exploration_final_eps': 0.05,
    },
    'a2c': {
        'learning_rate': 7e-4,
        'n_steps': 5,
        'gamma': 0.99,
        'gae_lambda': 1.0,
        'ent_coef': 0.01,
        'vf_coef': 0.5,
    }
}


class TrainingVisualizationCallback(BaseCallback):
    """
    Callback for visualizing training progress in real-time
    """
    def __init__(self, plot_freq=100, verbose=0):
        super().__init__(verbose)
        self.plot_freq = plot_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.timesteps = []
        self.current_episode_reward = 0
        self.current_episode_length = 0
        
        # Setup matplotlib for live plotting
        plt.ion()
        self.fig, self.axes = plt.subplots(2, 2, figsize=(12, 8))
        self.fig.suptitle('RL Training Progress', fontsize=16)
        
    def _on_step(self) -> bool:
        self.current_episode_reward += self.locals['rewards'][0]
        self.current_episode_length += 1
        
        # Check if episode ended
        if self.locals['dones'][0]:
            self.episode_rewards.append(self.current_episode_reward)
            self.episode_lengths.append(self.current_episode_length)
            self.timesteps.append(self.num_timesteps)
            
            self.current_episode_reward = 0
            self.current_episode_length = 0
            
            # Update plots
            if len(self.episode_rewards) % self.plot_freq == 0:
                self._update_plots()
        
        return True
    
    def _update_plots(self):
        """Update the training visualization plots"""
        if len(self.episode_rewards) < 2:
            return
        
        # Clear all axes
        for ax in self.axes.flat:
            ax.clear()
        
        # Plot 1: Episode Rewards
        self.axes[0, 0].plot(self.timesteps, self.episode_rewards, alpha=0.3, color='blue')
        if len(self.episode_rewards) >= 10:
            smoothed = np.convolve(self.episode_rewards, np.ones(10)/10, mode='valid')
            self.axes[0, 0].plot(self.timesteps[9:], smoothed, color='blue', linewidth=2)
        self.axes[0, 0].set_title('Episode Rewards')
        self.axes[0, 0].set_xlabel('Timesteps')
        self.axes[0, 0].set_ylabel('Reward')
        self.axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Episode Lengths
        self.axes[0, 1].plot(self.timesteps, self.episode_lengths, alpha=0.3, color='green')
        if len(self.episode_lengths) >= 10:
            smoothed = np.convolve(self.episode_lengths, np.ones(10)/10, mode='valid')
            self.axes[0, 1].plot(self.timesteps[9:], smoothed, color='green', linewidth=2)
        self.axes[0, 1].set_title('Episode Lengths')
        self.axes[0, 1].set_xlabel('Timesteps')
        self.axes[0, 1].set_ylabel('Length')
        self.axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Recent Performance (last 50 episodes)
        recent_rewards = self.episode_rewards[-50:]
        self.axes[1, 0].hist(recent_rewards, bins=20, color='orange', alpha=0.7, edgecolor='black')
        self.axes[1, 0].axvline(np.mean(recent_rewards), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(recent_rewards):.1f}')
        self.axes[1, 0].set_title('Recent Reward Distribution (Last 50 Episodes)')
        self.axes[1, 0].set_xlabel('Reward')
        self.axes[1, 0].set_ylabel('Frequency')
        self.axes[1, 0].legend()
        self.axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Statistics Summary
        self.axes[1, 1].axis('off')
        stats_text = f"""
        Training Statistics
        ───────────────────
        Total Episodes: {len(self.episode_rewards)}
        Total Timesteps: {self.num_timesteps:,}
        
        Last 10 Episodes:
        • Avg Reward: {np.mean(self.episode_rewards[-10:]):.1f}
        • Avg Length: {np.mean(self.episode_lengths[-10:]):.0f}
        
        Last 50 Episodes:
        • Avg Reward: {np.mean(self.episode_rewards[-50:]):.1f}
        • Avg Length: {np.mean(self.episode_lengths[-50:]):.0f}
        
        All Time:
        • Best Reward: {np.max(self.episode_rewards):.1f}
        • Worst Reward: {np.min(self.episode_rewards):.1f}
        • Avg Reward: {np.mean(self.episode_rewards):.1f}
        """
        self.axes[1, 1].text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
                            verticalalignment='center')
        
        plt.tight_layout()
        plt.tight_layout()
        plt.pause(0.001) # Short pause just to update GUI
    
    def close(self):
        plt.ioff()
        plt.close(self.fig)


def train_model(algorithm, timesteps, save_dir, visualize=False):
    """
    Train a single RL model
    """
    print(f"\n🚀 Training {algorithm.upper()} Model")
    print("="*60)
    
    # Environment setup
    params = HYPERPARAMS[algorithm]
    
    # Create environment
    render_mode = 'human' if visualize else None
    
    def make_env():
        env = BrickPongEnv(render_mode=render_mode, player_type='bottom')
        env = Monitor(env, f"{save_dir}/logs/{algorithm}") # Wrap with Monitor for logging
        return env
        
    # Create vectorized environment
    # Use DummyVecEnv if visualizing (required for rendering)
    # Use SubprocVecEnv otherwise for speed
    if visualize:
        env = DummyVecEnv([make_env])
        print("📺 Live Visualization ENABLED")
    else:
        env = SubprocVecEnv([make_env for _ in range(4)])
    
    # Eval environment
    eval_env = DummyVecEnv([make_env])
    
    # Policy kwargs with custom features extractor
    # Note: DQN uses a different net_arch format (list instead of dict)
    if algorithm == 'dqn':
        policy_kwargs = dict(
            features_extractor_class=BrickPongFeatureExtractor,
            features_extractor_kwargs=dict(features_dim=256),
            net_arch=[256, 256]  # DQN uses a simple list
        )
    else:
        policy_kwargs = dict(
            features_extractor_class=BrickPongFeatureExtractor,
            features_extractor_kwargs=dict(features_dim=256),
            net_arch=dict(pi=[256, 256], vf=[256, 256])  # Policy and value networks
        )
        
    # Create model
    tensorboard_log = f"{save_dir}/logs"
    
    if algorithm == 'ppo':
        model = PPO("MultiInputPolicy", env, verbose=1, tensorboard_log=tensorboard_log, 
                   policy_kwargs=policy_kwargs, **params)
    elif algorithm == 'dqn':
        model = DQN("MultiInputPolicy", env, verbose=1, tensorboard_log=tensorboard_log, 
                   policy_kwargs=policy_kwargs, **params)
    elif algorithm == 'a2c':
        model = A2C("MultiInputPolicy", env, verbose=1, tensorboard_log=tensorboard_log, 
                   policy_kwargs=policy_kwargs, **params)
                   
    # setup callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path=f"{save_dir}/{algorithm}",
        name_prefix=f"{algorithm}_model"
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"{save_dir}/{algorithm}",
        log_path=f"{save_dir}/{algorithm}",
        eval_freq=10000,
        deterministic=True,
        render=False
    )
    
    # Add training visualization callback
    viz_callback = TrainingVisualizationCallback()
    
    callbacks = CallbackList([checkpoint_callback, eval_callback, viz_callback])
    
    # Train
    try:
        model.learn(total_timesteps=timesteps, callback=callbacks, progress_bar=True)
        
        # Save final model
        final_path = f"{save_dir}/{algorithm}/{algorithm}_final"
        model.save(final_path)
        print(f"✅ Training completed!")
        print(f"💾 Final model saved to: {final_path}.zip")
        
        return model, final_path
        
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
        model.save(f"{save_dir}/{algorithm}/{algorithm}_interrupted")
        print(f"💾 Saved interrupted model")
        return model, None

def train_all_models(timesteps, save_dir, visualize=False):
    """Train all models sequentially"""
    models = {}
    
    # Train PPO
    models['ppo'] = train_model('ppo', timesteps, save_dir, visualize)
    print("\n✓ PPO training complete!\n")
    
    # Train DQN
    models['dqn'] = train_model('dqn', timesteps, save_dir, visualize)
    print("\n✓ DQN training complete!\n")
    
    # Train A2C
    models['a2c'] = train_model('a2c', timesteps, save_dir, visualize)
    print("\n✓ A2C training complete!\n")
    
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train RL models for Brick Pong')
    parser.add_argument('--algorithm', type=str, default='all', 
                       choices=['ppo', 'dqn', 'a2c', 'all'],
                       help='Which algorithm to train')
    parser.add_argument('--timesteps', type=int, default=500000,
                       help='Number of timesteps to train')
    parser.add_argument('--save-dir', type=str, default='trained_models',
                       help='Directory to save models')
    parser.add_argument('--test-mode', action='store_true',
                       help='Run in test mode with reduced timesteps')
    parser.add_argument('--visualize', action='store_true',
                       help='Enable live visualization of the game during training')
    
    args = parser.parse_args()
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🖥️  Using device: {device}")
    if device == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()
    
    if args.algorithm == 'all':
        train_all_models(args.timesteps, args.save_dir, visualize=args.visualize)
    else:
        # Note: train_model arguments have changed (algorithm, timesteps, save_dir, visualize)
        # We need to adapt the call slightly or update train_model signature to handle test_mode if needed
        # Actually my new train_model signature removed 'test_mode' arg and just uses timesteps.
        # Let's clean that up.
        timesteps = 10000 if args.test_mode else args.timesteps
        train_model(args.algorithm, timesteps, args.save_dir, visualize=args.visualize)
    
    print("\n✨ Training script completed!")
