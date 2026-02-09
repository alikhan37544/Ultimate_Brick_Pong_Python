# 🤖 RL Training & Visualization System

## Quick Start Guide

This system allows you to train multiple reinforcement learning models to play Brick Pong and watch them compete with amazing visualizations!

## 📦 Installation

```bash
# Install all dependencies
pip install -r requirements.txt
```

## 🚀 Usage

### 1. Train Models

Train all three model types (PPO, DQN, A2C):

```bash
# Train all models (recommended)
python train_rl_models.py --algorithm all --timesteps 500000

# Or train individually
python train_rl_models.py --algorithm ppo --timesteps 500000
python train_rl_models.py --algorithm dqn --timesteps 500000
python train_rl_models.py --algorithm a2c --timesteps 500000

# Quick test run (10k timesteps)
python train_rl_models.py --algorithm ppo --test-mode
```

**Training will take approximately:**
- PPO: 30-40 minutes
- DQN: 40-50 minutes  
- A2C: 25-35 minutes
- Total for all three: ~2 hours

Models are automatically saved to `trained_models/` with checkpoints every 10k steps.

### 2. Visualize Models Playing

Watch two trained models compete head-to-head with live insights:

```bash
python visualize_models.py \
    --model1 trained_models/ppo/best_model.zip \
    --model2 trained_models/dqn/best_model.zip \
    --episodes 5 \
    --fps 60
```

**What you'll see:**
- 🎮 Live gameplay visualization
- 📊 Real-time action probability charts
- 💎 Q-value displays (for DQN)
- 🎯 Confidence indicators
- 📈 Match statistics
- ⚡ State value estimates

**Controls:**
- `SPACE`: Skip to next episode
- `ESC`: Exit visualization

### 3. Run Tournament

Compare all models in a round-robin tournament:

```bash
python model_comparison.py --episodes 10
```

**Generates:**
- Win/loss records for each matchup
- Head-to-head heatmaps
- Radar charts showing strengths
- Statistical analysis
- CSV reports and PNG visualizations

Results saved to `tournament_results/`

### 4. Monitor Training (Optional)

View detailed training metrics using TensorBoard:

```bash
tensorboard --logdir trained_models/logs
```

Then open `http://localhost:6006` in your browser.

## 🎨 Visualization Features

### During Model Competition:
1. **Action Probability Charts** - See what each model is thinking
2. **Q-Value Displays** - For DQN, see estimated value of each action
3. **Confidence Meters** - How certain is the model about its choice?
4. **State Values** - Current state value estimation
5. **Match Statistics** - Live win/loss tracking

### During Training:
1. **Episode Rewards Graph** - See improvement over time
2. **Episode Length Trends** - How long models survive
3. **Reward Distribution** - Histogram of recent performance
4. **Live Statistics** - Real-time training metrics

## 📁 Project Structure

```
Ultimate_Brick_Pong_Python/
├── game/
│   └── multi_brick.py          # Original game
├── rl_environment.py            # Gymnasium environment wrapper
├── custom_networks.py           # Neural network architectures
├── train_rl_models.py           # Training script
├── visualize_models.py          # Head-to-head visualization
├── model_comparison.py          # Tournament system
├── trained_models/              # Saved models (created during training)
│   ├── ppo/
│   ├── dqn/
│   ├── a2c/
│   └── logs/                    # TensorBoard logs
└── tournament_results/          # Tournament outputs (created when run)
```

## 🧠 Model Details

### PPO (Proximal Policy Optimization)
- **Best for:** Stable learning, good all-around performance
- **Strengths:** Sample efficient, reliable convergence
- **Architecture:** Policy + Value networks with attention

### DQN (Deep Q-Network)
- **Best for:** Discrete action spaces, value-based learning
- **Strengths:** Proven track record, experience replay
- **Architecture:** Dueling network (separate value and advantage streams)

### A2C (Advantage Actor-Critic)
- **Best for:** Fast training, policy gradient methods
- **Strengths:** Lower variance than vanilla policy gradient
- **Architecture:** Shared feature extractor with policy and value heads

All models use:
- **Custom feature extraction** with attention mechanisms
- **Separate processing** for paddles, balls, bricks, power-ups
- **Interpretable intermediate layers** for visualization

## 🎯 Reward Structure

The environment rewards:
- **+1.0** - Hitting ball with paddle
- **+10-100** - Destroying bricks (based on type)
- **+5.0** - Collecting power-ups
- **+0.01** - Keeping ball alive (per frame)
- **-20.0** - Losing a ball
- **-50.0** - Game over (lost 5 balls)
- **+100.0** - Level complete

## 💡 Tips for Best Results

1. **Training Duration**: 500k timesteps is a good starting point. For better performance, try 1-2M timesteps.

2. **Hyperparameter Tuning**: Models use default hyperparameters. For better results, adjust in `train_rl_models.py`:
   - Learning rate
   - Batch size
   - Network architecture

3. **Multiple Runs**: Train each model 2-3 times and keep the best one.

4. **Checkpoints**: Models save every 10k steps. If training is interrupted, you can resume from checkpoints.

5. **GPU Acceleration**: Training will automatically use GPU if available (CUDA). This speeds up training by 3-5x.

## 🐛 Troubleshooting

**Issue:** `ImportError: No module named 'gymnasium'`
- **Fix:** Run `pip install -r requirements.txt`

**Issue:** Training is very slow
- **Fix:** Reduce `--timesteps` or ensure GPU is being used
- Check with: `python -c "import torch; print(torch.cuda.is_available())"`

**Issue:** Pygame window not showing
- **Fix:** Ensure you're not in a headless environment
- Try `render_mode=None` for training without visualization

**Issue:** Models not improving
- **Fix:** Train for more timesteps (try 1M+)
- Check reward function in `rl_environment.py`
- Verify game is playable: `python game/multi_brick.py`

## 📊 Example Workflow

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Test the environment
python rl_environment.py

# 3. Train models (can run in parallel in different terminals)
python train_rl_models.py --algorithm ppo --timesteps 500000 &
python train_rl_models.py --algorithm dqn --timesteps 500000 &
python train_rl_models.py --algorithm a2c --timesteps 500000 &

# 4. While training, monitor progress
tensorboard --logdir trained_models/logs

# 5. After training, visualize best models
python visualize_models.py \
    --model1 trained_models/ppo/best_model.zip \
    --model2 trained_models/dqn/best_model.zip \
    --episodes 5

# 6. Run full tournament
python model_comparison.py --episodes 20

# 7. Check results
# - Open tournament_results/tournament_summary.png
# - Review tournament_results/standings.csv
```

## 🎉 Have Fun!

Watch your AI models learn to master Brick Pong and compete against each other!

For questions or issues, check the code comments or modify the reward function to suit your needs.

---

**Created by:** Antigravity AI  
**Game by:** Ultimate Brick Pong Team
