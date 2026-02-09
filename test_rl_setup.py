"""
Quick test script to verify the RL environment works correctly
"""

import sys
import numpy as np

print("🧪 Testing RL Environment Setup\n")
print("="*60)

# Test 1: Import checks
print("\n1️⃣  Testing imports...")
try:
    import pygame
    print("   ✓ pygame")
except ImportError as e:
    print(f"   ✗ pygame: {e}")
    sys.exit(1)

try:
    import gymnasium
    print("   ✓ gymnasium")
except ImportError as e:
    print(f"   ✗ gymnasium: {e}")
    sys.exit(1)

try:
    import torch
    print(f"   ✓ torch (version {torch.__version__})")
    if torch.cuda.is_available():
        print(f"   ✓ CUDA available: {torch.cuda.get_device_name(0)}")
    else:
        print("   ⚠ CUDA not available (CPU only)")
except ImportError as e:
    print(f"   ✗ torch: {e}")
    sys.exit(1)

try:
    from stable_baselines3 import PPO, DQN, A2C
    print("   ✓ stable-baselines3")
except ImportError as e:
    print(f"   ✗ stable-baselines3: {e}")
    print("\n   Please install: pip install stable-baselines3[extra]")
    sys.exit(1)

try:
    import matplotlib
    print("   ✓ matplotlib")
except ImportError as e:
    print(f"   ✗ matplotlib: {e}")
    sys.exit(1)

# Test 2: Environment creation
print("\n2️⃣  Testing environment creation...")
try:
    from rl_environment import BrickPongEnv
    env = BrickPongEnv(render_mode=None, max_steps=100)
    print("   ✓ BrickPongEnv created")
    
    obs, info = env.reset()
    print(f"   ✓ Environment reset successful")
    print(f"   ✓ Observation shape: {obs.shape}")
    print(f"   ✓ Action space: {env.action_space}")
    
except Exception as e:
    print(f"   ✗ Error creating environment: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Run a few steps
print("\n3️⃣  Testing environment steps...")
try:
    total_reward = 0
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        if terminated or truncated:
            obs, info = env.reset()
    
    print(f"   ✓ Ran 10 steps successfully")
    print(f"   ✓ Total reward: {total_reward:.2f}")
    env.close()
except Exception as e:
    print(f"   ✗ Error during steps: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Custom networks
print("\n4️⃣  Testing custom neural networks...")
try:
    from custom_networks import BrickPongFeatureExtractor, DQNNetwork
    from gymnasium import spaces
    
    obs_space = spaces.Box(low=0, high=1, shape=(197,), dtype=np.float32)
    extractor = BrickPongFeatureExtractor(obs_space, features_dim=256)
    
    dummy_obs = torch.randn(4, 197)
    features = extractor(dummy_obs)
    
    print(f"   ✓ Feature extractor output shape: {features.shape}")
    print(f"   ✓ Custom networks working")
except Exception as e:
    print(f"   ✗ Error with custom networks: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Model creation
print("\n5️⃣  Testing model creation...")
try:
    from stable_baselines3.common.vec_env import DummyVecEnv
    from custom_networks import BrickPongFeatureExtractor
    
    def make_env():
        env = BrickPongEnv(render_mode=None, max_steps=100)
        return env
    
    vec_env = DummyVecEnv([make_env])
    
    policy_kwargs = dict(
        features_extractor_class=BrickPongFeatureExtractor,
        features_extractor_kwargs=dict(features_dim=256)
    )
    
    model = PPO('MlpPolicy', vec_env, verbose=0, policy_kwargs=policy_kwargs)
    print("   ✓ PPO model created")
    
    # Test prediction
    obs = vec_env.reset()
    action, _states = model.predict(obs)
    print(f"   ✓ Model prediction works: action = {action}")
    
    vec_env.close()
except Exception as e:
    print(f"   ✗ Error creating model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# All tests passed
print("\n" + "="*60)
print("✅ ALL TESTS PASSED!")
print("="*60)
print("\n🚀 You're ready to train models!")
print("\nNext steps:")
print("  1. Train a model:")
print("     python train_rl_models.py --algorithm ppo --test-mode")
print("\n  2. For full training:")
print("     python train_rl_models.py --algorithm all --timesteps 500000")
print("\n  3. See RL_QUICKSTART.md for more information")
print("\n" + "="*60)
