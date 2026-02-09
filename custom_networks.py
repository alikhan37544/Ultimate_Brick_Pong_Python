"""
Custom Neural Network Architectures for Brick Pong RL
Includes attention mechanisms and interpretable intermediate layers for visualization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import gymnasium as gym


class AttentionModule(nn.Module):
    """
    Attention mechanism to focus on important parts of the game state
    (e.g., balls near the paddle, nearby bricks)
    """
    def __init__(self, input_dim, attention_dim=64):
        super().__init__()
        self.attention_dim = attention_dim
        
        self.query = nn.Linear(input_dim, attention_dim)
        self.key = nn.Linear(input_dim, attention_dim)
        self.value = nn.Linear(input_dim, attention_dim)
        
        self.output = nn.Linear(attention_dim, input_dim)
        
    def forward(self, x):
        """
        x: (batch_size, features)
        Returns: attended features and attention weights for visualization
        """
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        
        # Compute attention scores
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.attention_dim ** 0.5)
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # Apply attention
        attended = torch.matmul(attention_weights, V)
        output = self.output(attended)
        
        return output, attention_weights


class BrickPongFeatureExtractor(BaseFeaturesExtractor):
    """
    Custom feature extractor for Brick Pong with attention mechanism
    
    Architecture:
    - Separate processing for paddle, balls, bricks, power-ups
    - Attention mechanism for ball-paddle and ball-brick interactions
    - Fusion layer to combine all features
    """
    def __init__(self, observation_space: gym.Space, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        
        # Calculate input dimensions based on observation space
        self.obs_dim = observation_space.shape[0]
        
        # Dimensions for each component (from rl_environment.py)
        self.paddle_dim = 2
        self.ball_dim = 30  # 6 balls * 5 features
        self.brick_dim = 140  # 14x10 grid
        self.powerup_dim = 12  # 3 powerups * 4 features
        self.meta_dim = 3
        
        # Paddle feature extractor
        self.paddle_net = nn.Sequential(
            nn.Linear(self.paddle_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU()
        )
        
        # Ball feature extractor
        self.ball_net = nn.Sequential(
            nn.Linear(self.ball_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU()
        )
        
        # Brick feature extractor (use Conv1D to process grid)
        self.brick_net = nn.Sequential(
            nn.Linear(self.brick_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        
        # Power-up feature extractor
        self.powerup_net = nn.Sequential(
            nn.Linear(self.powerup_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU()
        )
        
        # Metadata extractor
        self.meta_net = nn.Sequential(
            nn.Linear(self.meta_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU()
        )
        
        # Attention module for ball-paddle interaction
        combined_dim = 64 + 128  # paddle + ball
        self.ball_paddle_attention = AttentionModule(combined_dim, attention_dim=64)
        
        # Fusion layer
        total_features = combined_dim + 128 + 64 + 32  # All processed features
        self.fusion = nn.Sequential(
            nn.Linear(total_features, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, features_dim),
            nn.ReLU()
        )
        
        # Store intermediate activations for visualization
        self.attention_weights = None
        self.paddle_features = None
        self.ball_features = None
        self.brick_features = None
        
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Extract features from observations
        
        Args:
            observations: (batch_size, obs_dim)
            
        Returns:
            features: (batch_size, features_dim)
        """
        # Split observation into components
        idx = 0
        
        # Paddle features
        paddle_obs = observations[:, idx:idx+self.paddle_dim]
        idx += self.paddle_dim
        self.paddle_features = self.paddle_net(paddle_obs)
        
        # Ball features
        ball_obs = observations[:, idx:idx+self.ball_dim]
        idx += self.ball_dim
        self.ball_features = self.ball_net(ball_obs)
        
        # Brick features
        brick_obs = observations[:, idx:idx+self.brick_dim]
        idx += self.brick_dim
        self.brick_features = self.brick_net(brick_obs)
        
        # Power-up features
        powerup_obs = observations[:, idx:idx+self.powerup_dim]
        idx += self.powerup_dim
        powerup_features = self.powerup_net(powerup_obs)
        
        # Metadata features
        meta_obs = observations[:, idx:idx+self.meta_dim]
        meta_features = self.meta_net(meta_obs)
        
        # Apply attention to ball-paddle interaction
        ball_paddle_combined = torch.cat([self.paddle_features, self.ball_features], dim=-1)
        attended_features, self.attention_weights = self.ball_paddle_attention(ball_paddle_combined)
        
        # Combine all features
        all_features = torch.cat([
            attended_features,
            self.brick_features,
            powerup_features,
            meta_features
        ], dim=-1)
        
        # Final fusion
        output = self.fusion(all_features)
        
        return output
    
    def get_attention_weights(self):
        """Return the latest attention weights for visualization"""
        if self.attention_weights is not None:
            return self.attention_weights.detach().cpu().numpy()
        return None
    
    def get_intermediate_features(self):
        """Return intermediate features for visualization"""
        return {
            'paddle': self.paddle_features.detach().cpu().numpy() if self.paddle_features is not None else None,
            'ball': self.ball_features.detach().cpu().numpy() if self.ball_features is not None else None,
            'brick': self.brick_features.detach().cpu().numpy() if self.brick_features is not None else None,
            'attention': self.get_attention_weights()
        }


class LSTMFeatureExtractor(BaseFeaturesExtractor):
    """
    Feature extractor with LSTM for temporal processing
    Useful for tracking ball trajectories over time
    """
    def __init__(self, observation_space: gym.Space, features_dim: int = 256, lstm_hidden: int = 128):
        super().__init__(observation_space, features_dim)
        
        self.obs_dim = observation_space.shape[0]
        
        # Initial feature extraction
        self.feature_net = nn.Sequential(
            nn.Linear(self.obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU()
        )
        
        # LSTM for temporal processing
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # Output layer
        self.output = nn.Sequential(
            nn.Linear(lstm_hidden, features_dim),
            nn.ReLU()
        )
        
        # Hidden state (will be managed externally for proper episode handling)
        self.lstm_hidden = None
        
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Extract features with temporal context"""
        batch_size = observations.shape[0]
        
        # Extract features
        features = self.feature_net(observations)
        
        # Add sequence dimension
        features = features.unsqueeze(1)  # (batch, 1, features)
        
        # Process through LSTM
        if self.lstm_hidden is None or self.lstm_hidden[0].shape[1] != batch_size:
            # Initialize hidden state
            device = observations.device
            self.lstm_hidden = (
                torch.zeros(2, batch_size, 128).to(device),
                torch.zeros(2, batch_size, 128).to(device)
            )
        
        lstm_out, self.lstm_hidden = self.lstm(features, self.lstm_hidden)
        
        # Detach hidden state to prevent backprop through time across episode boundaries
        self.lstm_hidden = tuple(h.detach() for h in self.lstm_hidden)
        
        # Get output
        output = self.output(lstm_out[:, -1, :])  # Take last timestep
        
        return output
    
    def reset_hidden(self):
        """Reset LSTM hidden state (call at episode start)"""
        self.lstm_hidden = None


class DQNNetwork(nn.Module):
    """
    Custom DQN network with dueling architecture
    Separate value and advantage streams
    """
    def __init__(self, observation_dim, action_dim, features_dim=256):
        super().__init__()
        
        # Shared feature extractor
        self.features = nn.Sequential(
            nn.Linear(observation_dim, 256),
            nn.ReLU(),
            nn.Linear(256, features_dim),
            nn.ReLU()
        )
        
        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(features_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(features_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )
        
        # Store for visualization
        self.last_value = None
        self.last_advantages = None
        
    def forward(self, x):
        """
        Forward pass with dueling architecture
        Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        """
        features = self.features(x)
        
        value = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        # Store for visualization
        self.last_value = value.detach()
        self.last_advantages = advantages.detach()
        
        # Combine value and advantages
        q_values = value + (advantages - advantages.mean(dim=1, keepdim=True))
        
        return q_values
    
    def get_value_and_advantages(self):
        """Return separate value and advantage estimates for visualization"""
        return {
            'value': self.last_value.cpu().numpy() if self.last_value is not None else None,
            'advantages': self.last_advantages.cpu().numpy() if self.last_advantages is not None else None
        }


# Test the networks
if __name__ == "__main__":
    print("Testing custom neural networks...")
    
    # Create dummy observation space
    from gymnasium import spaces
    obs_space = spaces.Box(low=0, high=1, shape=(197,), dtype='float32')  # From environment
    
    # Test feature extractor
    print("\n1. Testing BrickPongFeatureExtractor...")
    extractor = BrickPongFeatureExtractor(obs_space, features_dim=256)
    dummy_obs = torch.randn(4, 197)  # Batch of 4
    features = extractor(dummy_obs)
    print(f"   Output shape: {features.shape}")
    print(f"   Attention weights shape: {extractor.get_attention_weights().shape}")
    
    # Test LSTM extractor
    print("\n2. Testing LSTMFeatureExtractor...")
    lstm_extractor = LSTMFeatureExtractor(obs_space, features_dim=256)
    features = lstm_extractor(dummy_obs)
    print(f"   Output shape: {features.shape}")
    
    # Test DQN network
    print("\n3. Testing DQNNetwork...")
    dqn = DQNNetwork(observation_dim=197, action_dim=3)
    q_values = dqn(dummy_obs)
    print(f"   Q-values shape: {q_values.shape}")
    val_adv= dqn.get_value_and_advantages()
    print(f"   Value shape: {val_adv['value'].shape}")
    print(f"   Advantages shape: {val_adv['advantages'].shape}")
    
    print("\n✓ All networks tested successfully!")
