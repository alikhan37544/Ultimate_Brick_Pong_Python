"""
RL Environment Wrapper for Brick Pong using Proper Game State
This environment wraps the real game logic from game/game_state.py
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
from game.game_state import GameState, GAME_WIDTH, SCREEN_HEIGHT, PADDLE_WIDTH, BRICK_WIDTH, BRICK_HEIGHT, BRICK_GAP

class BrickPongEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, render_mode=None, max_steps=10000, player_type='bottom', fps_limit=None):
        super(BrickPongEnv, self).__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.player_type = player_type
        self.fps_limit = fps_limit
        
        # Initialize GameState
        self.game_state = GameState(player_type=player_type)
        
        # Observation space definition
        # 1. Paddles: [p_x, p_width, ai_x, ai_width] normalized
        # 2. Balls (6 slots): [x, y, vx, vy, active] * 6
        # 3. Bricks (14x10 grid): [type] normalized (0 if absent, type/5 if present)
        # 4. Powerups (6 slots): [x, y, type_idx, active] * 6
        # 5. Metadata: [level, score, time_to_mult, player_balls_lost, ai_balls_lost]
        
        paddle_dim = 4
        ball_dim = 6 * 5
        brick_dim = 14 * 10
        powerup_dim = 6 * 4
        meta_dim = 5
        
        self.obs_dim = paddle_dim + ball_dim + brick_dim + powerup_dim + meta_dim
        
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(self.obs_dim,), dtype=np.float32
        )
        
        # Action space: 0=Left, 1=Stay, 2=Right
        self.action_space = spaces.Discrete(3)
        
        self.screen = None
        self.clock = None
        self.steps = 0
        
        # Powerup type mapping
        self.powerup_types = ["speed", "size", "multi", "score", "laser", "slow"]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.game_state.reset()
        self.steps = 0
        self.total_reward = 0
        
        if self.render_mode == "human" and self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((GAME_WIDTH, SCREEN_HEIGHT))
            pygame.display.set_caption("Brick Pong RL Training")
            self.clock = pygame.time.Clock()
            
        return self._get_observation(), {}

    def step(self, action):
        self.steps += 1
        
        # Execute game step (16ms = 60fps)
        reward, terminated, info = self.game_state.step(action, dt_ms=16)
        
        # Check step limit
        truncated = False
        if self.steps >= self.max_steps:
            truncated = True
            
        obs = self._get_observation()
        self.total_reward += reward
        
        if self.render_mode == "human":
            self._render_frame()
            
        return obs, reward, terminated, truncated, info

    def _get_observation(self):
        obs = []
        
        # 1. Paddles (Normalized)
        obs.append(self.game_state.player_paddle.rect.centerx / GAME_WIDTH)
        obs.append(self.game_state.player_paddle.rect.width / (PADDLE_WIDTH * 2))
        obs.append(self.game_state.ai_paddle.rect.centerx / GAME_WIDTH)
        obs.append(self.game_state.ai_paddle.rect.width / (PADDLE_WIDTH * 2))
        
        # 2. Balls (Max 6)
        for i in range(6):
            if i < len(self.game_state.balls):
                ball = self.game_state.balls[i]
                # Improved normalization range
                # Vx/Vy range is roughly -12 to +12
                # Use sigmoid or just wider linear range
                vx_norm = (ball.vx + 15) / 30
                vy_norm = (ball.vy + 15) / 30
                
                obs.extend([
                    ball.rect.centerx / GAME_WIDTH,
                    ball.rect.centery / SCREEN_HEIGHT,
                    np.clip(vx_norm, 0, 1),
                    np.clip(vy_norm, 0, 1),
                    1.0 # Active
                ])
            else:
                obs.extend([0.5, 0.5, 0.5, 0.5, 0.0]) # Inactive
        
        # 3. Bricks (14x10 grid)
        # We need a 1D array representing the grid
        brick_grid = np.zeros(140, dtype=np.float32)
        
        offset_x = (GAME_WIDTH - (14 * 70 + 13 * 5)) // 2
        offset_y = 100
        
        for brick in self.game_state.bricks:
            # Calculate grid position based on coordinates
            col = int((brick.rect.x - offset_x) / (BRICK_WIDTH + BRICK_GAP) + 0.5)
            row = int((brick.rect.y - offset_y) / (BRICK_HEIGHT + BRICK_GAP) + 0.5)
            
            if 0 <= row < 10 and 0 <= col < 14:
                idx = row * 14 + col
                # Normalize type: 1-5 -> 0.2-1.0
                brick_grid[idx] = brick.type / 5.0
        
        obs.extend(brick_grid)
        
        # 4. Powerups (Max 6)
        for i in range(6):
            if i < len(self.game_state.power_ups):
                p = self.game_state.power_ups[i]
                try:
                    p_type_idx = self.powerup_types.index(p.type) / len(self.powerup_types)
                except:
                    p_type_idx = 0
                
                obs.extend([
                    p.rect.centerx / GAME_WIDTH,
                    p.rect.centery / SCREEN_HEIGHT,
                    p_type_idx,
                    1.0
                ])
            else:
                obs.extend([0.0, 0.0, 0.0, 0.0])
                
        # 5. Metadata
        time_to_mult = max(0, 30000 - (self.game_state.current_time_ms - self.game_state.last_ball_mult_time)) / 30000
        
        obs.extend([
            self.game_state.level / 10.0, # Level
            self.game_state.score / 5000.0, # Approximate normalization
            time_to_mult,
            self.game_state.player_balls_lost / 5.0,
            self.game_state.ai_balls_lost / 5.0
        ])
        
        return np.array(obs, dtype=np.float32)

    def render(self):
        return self._render_frame()

    def _render_frame(self):
        if self.screen is None:
            return
            
        # Clear screen with background logic
        # Gradient background
        for y in range(0, SCREEN_HEIGHT, 4):
            color_value = 20 + (y / SCREEN_HEIGHT * 30)
            pygame.draw.rect(self.screen, (0, 0, color_value), pygame.Rect(0, y, GAME_WIDTH, 4))
            
        # Draw game state (using accessing internal objects directly)
        gs = self.game_state
        
        # Bricks
        for brick in gs.bricks:
            pygame.draw.rect(self.screen, brick.color, brick.rect)
            
        # Paddles
        pygame.draw.rect(self.screen, (255, 255, 255), gs.player_paddle.rect)
        pygame.draw.rect(self.screen, (255, 255, 255), gs.ai_paddle.rect)
        
        # Balls
        for ball in gs.balls:
            pygame.draw.ellipse(self.screen, (255, 255, 255), ball.rect)
            
        # Powerups
        for p in gs.power_ups:
            pygame.draw.ellipse(self.screen, p.color, p.rect)
            
        if self.render_mode == "human":
            pygame.display.flip()
            
            # FPS Control: Only sleep if limit is set
            if self.fps_limit is not None:
                self.clock.tick(self.fps_limit)
            else:
                self.clock.tick() # Update internal clock but don't limit FPS
            
    def close(self):
        if self.screen is not None:
            pygame.display.quit()
            pygame.quit()
            self.screen = None
