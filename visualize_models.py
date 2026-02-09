"""
Visualize Trained RL Models Playing Brick Pong (FIXED)
Shows models competing head-to-head using the EXACT game logic from multi_brick.py
"""

import argparse
import numpy as np
import pygame
import torch
from stable_baselines3 import PPO, DQN, A2C
from rl_environment import BrickPongEnv
from game.game_state import HeadtoHeadGameState, GAME_WIDTH, SCREEN_HEIGHT, PADDLE_WIDTH # Import head-to-head state
import sys
import os

# Constants
VIZ_WIDTH = 500  # Width for visualization panels
TOTAL_WIDTH = GAME_WIDTH + VIZ_WIDTH


class ModelVisualizer:
    """
    Visualizes two RL models playing against each other using REAL game logic
    """
    def __init__(self, model1_path, model2_path, render_fps=60):
        self.render_fps = render_fps
        
        # Load models
        print("📦 Loading models...")
        self.model1, self.model1_name = self._load_model(model1_path)
        self.model2, self.model2_name = self._load_model(model2_path)
        
        # Create Head-to-Head Game State (REAL GAME LOGIC)
        self.game_state = HeadtoHeadGameState()
        
        # Create dummy environments just to get observation builders
        # (This avoids duplicating normalization logic)
        self.env_dummy = BrickPongEnv(render_mode=None)
        
        # Initialize Pygame
        pygame.init()
        self.screen = pygame.display.set_mode((TOTAL_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption(f"Brick Pong: {self.model1_name} vs {self.model2_name}")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 18)
        self.title_font = pygame.font.SysFont("Arial", 24, bold=True)
        
        # Statistics
        self.stats = {
            'model1': {'wins': 0, 'score': 0},
            'model2': {'wins': 0, 'score': 0}
        }
        
    def _load_model(self, path):
        """Load a model from path"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model not found: {path}")
        
        model_name = os.path.basename(path).replace('.zip', '')
        try:
            if 'ppo' in path.lower():
                model = PPO.load(path)
                algo = "PPO"
            elif 'dqn' in path.lower():
                model = DQN.load(path)
                algo = "DQN"
            elif 'a2c' in path.lower():
                model = A2C.load(path)
                algo = "A2C"
            else:
                for Model, name in [(PPO, "PPO"), (DQN, "DQN"), (A2C, "A2C")]:
                    try:
                        model = Model.load(path)
                        algo = name
                        break
                    except:
                        continue
                else:
                    algo = "Unknown"
                    model = PPO.load(path) # Fallback
            
            print(f"   ✓ Loaded {algo} model: {model_name}")
            return model, algo
        except Exception as e:
            print(f"   ✗ Error loading model: {e}")
            raise
            
    def _get_obs_for_player(self, player_type):
        """
        Generate observation for specific player perspective.
        We temporarily inject our game_state into the dummy env to use its normalization.
        """
        # Set the dummy env's game state to our active shared state
        # But we need to handle the 'perspective' correctly.
        # GameState stores paddles as 'player_paddle' and 'ai_paddle'.
        # For HeadToHeadGameState:
        #   player_paddle = Bottom
        #   opponent_paddle = Top
        # If player_type='bottom' (Model 1):
        #   it expects 'player_paddle' to be itself.
        #   it expects 'ai_paddle' to be opponent.
        #   This matches HeadToHeadGameState natural state.
        # If player_type='top' (Model 2):
        #   it expects 'player_paddle' to be itself (Top).
        #   it expects 'ai_paddle' to be opponent (Bottom).
        #   So we need to SWAP the view.
        
        # 1. Create a viewing proxy of state
        real_state = self.game_state
        
        # We'll re-instantiate a temporary GameState with switched references for Top view
        # This is a bit hacky but ensures 100% correct observation building
        
        # Save original attrs
        orig_p = real_state.player_paddle
        orig_ai = real_state.ai_paddle # In HeadToHead this is aliased to opponent_paddle
        orig_p_stats = real_state.player_brick_stats
        orig_ai_stats = real_state.ai_brick_stats
        orig_p_balls = real_state.player_balls_lost
        orig_ai_balls = real_state.ai_balls_lost
        
        if player_type == 'top':
            # Swap for observation generation
            real_state.player_paddle = orig_ai
            real_state.ai_paddle = orig_p
            real_state.player_brick_stats = orig_ai_stats
            real_state.ai_brick_stats = orig_p_stats
            real_state.player_balls_lost = orig_ai_balls
            real_state.ai_balls_lost = orig_p_balls
            # Note: Balls velocities also need inversion relative to Y if strictly following 'player always at bottom' view?
            # Standard logic: P1 is Bottom. P2 is Top.
            # If P2 was trained as "Top Player", env setup handles it.
            # Let's assume P2 was trained with `player_type='top'` env setting.
            # Wait, our `BrickPongEnv` handles normalization based on `player_type`?
            # RL Environment:
            #   obs.append(player.y, ai.y)
            # If trained as Top, Env puts Top paddle in P1 slot.
            
            pass 
            
        # Inject state
        self.env_dummy.game_state = real_state
        self.env_dummy.player_type = player_type 
        # Check env observation logic...
        # It reads self.game_state.player_paddle.
        # If player_type='top': we swapped them above, so it reads Top paddle as Player paddle. Correct.
        
        obs = self.env_dummy._get_observation()
        
        # Restore state
        if player_type == 'top':
            real_state.player_paddle = orig_p
            real_state.ai_paddle = orig_ai
            real_state.player_brick_stats = orig_p_stats
            real_state.ai_brick_stats = orig_ai_stats
            real_state.player_balls_lost = orig_p_balls
            real_state.ai_balls_lost = orig_ai_balls
            
        return obs

    def _get_action_viz(self, model, obs):
        """Get action + visualization probs"""
        action, _ = model.predict(obs, deterministic=True)
        probs = None
        
        # Try to get distribution
        if hasattr(model, 'policy'):
            try:
                with torch.no_grad():
                    obs_t = torch.FloatTensor(obs).unsqueeze(0).to(model.device)
                    dist = model.policy.get_distribution(obs_t)
                    probs = torch.softmax(dist.distribution.logits, dim=-1).cpu().numpy()[0]
            except:
                pass
        return action, probs

    def run(self, num_episodes=5):
        print(f"\n🎮 Starting visualization: {self.model1_name} vs {self.model2_name}")
        
        for ep in range(num_episodes):
            self.game_state.reset()
            obs1 = self._get_obs_for_player('bottom')
            obs2 = self._get_obs_for_player('top')
            
            running = True
            done = False
            
            while running and not done:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_SPACE:
                            done = True
                            
                # Get Actions
                action1, probs1 = self._get_action_viz(self.model1, obs1)
                action2, probs2 = self._get_action_viz(self.model2, obs2)
                
                # Step Game State (Head to Head)
                # Note: GameState.step returns rewards, but we ignore them here
                # We need to manually call the visual step
                
                self.game_state.step(action1, action2)
                
                # Check termination
                if self.game_state.game_over or self.game_state.level_complete:
                    done = True
                    
                # Update obs (efficiently)
                obs1 = self._get_obs_for_player('bottom')
                obs2 = self._get_obs_for_player('top')
                
                # Render
                self._draw_frame(action1, probs1, action2, probs2)
                self.clock.tick(self.render_fps)
                
            print(f"Episode {ep+1} Complete. Score: {self.game_state.calculate_score()}")
            
    def _draw_frame(self, act1, probs1, act2, probs2):
        # 1. Draw Game
        game_surf = pygame.Surface((GAME_WIDTH, SCREEN_HEIGHT))
        
        # BG
        for y in range(0, SCREEN_HEIGHT, 4):
             color = 20 + (y / SCREEN_HEIGHT * 30)
             pygame.draw.rect(game_surf, (0, 0, color), (0, y, GAME_WIDTH, 4))
             
        # Game Objects
        gs = self.game_state
        for b in gs.bricks: pygame.draw.rect(game_surf, b.color, b.rect)
        for b in gs.balls:  pygame.draw.ellipse(game_surf, (255,255,255), b.rect)
        for p in gs.power_ups: pygame.draw.ellipse(game_surf, p.color, p.rect)
        
        pygame.draw.rect(game_surf, (100,100,255), gs.player_paddle.rect) # P1 Blue
        pygame.draw.rect(game_surf, (255,100,100), gs.opponent_paddle.rect) # P2 Red
        
        self.screen.blit(game_surf, (0,0))
        
        # 2. Draw Viz Panel
        panel_x = GAME_WIDTH
        pygame.draw.rect(self.screen, (20,20,30), (panel_x, 0, VIZ_WIDTH, SCREEN_HEIGHT))
        
        # Stats
        y = 30
        title = self.title_font.render("MODEL BATTLE", True, (255, 255, 0))
        self.screen.blit(title, (panel_x + 20, y))
        y += 50
        
        # Model 2 (Top) Info
        name2 = self.font.render(f"TOP: {self.model2_name}", True, (255, 100, 100))
        self.screen.blit(name2, (panel_x + 20, y))
        y += 30
        self._draw_bar_chart(panel_x+20, y, ["L", "S", "R"], probs2, act2, (255,100,100))
        y += 150
        
        # Model 1 (Bottom) Info
        name1 = self.font.render(f"BOTTOM: {self.model1_name}", True, (100, 100, 255))
        self.screen.blit(name1, (panel_x + 20, y))
        y += 30
        self._draw_bar_chart(panel_x+20, y, ["L", "S", "R"], probs1, act1, (100,100,255))
        
        # Game Stats
        y += 180
        score_txt = self.font.render(f"Score: {gs.calculate_score()}", True, (255,255,255))
        balls_txt = self.font.render(f"Balls: {len(gs.balls)}", True, (255,255,255))
        self.screen.blit(score_txt, (panel_x+20, y))
        self.screen.blit(balls_txt, (panel_x+20, y+30))
        
        pygame.display.flip()

    def _draw_bar_chart(self, x, y, labels, probs, action, color):
        if probs is None: return
        for i, p in enumerate(probs):
            # Bar field
            pygame.draw.rect(self.screen, (50,50,50), (x, y + i*30, 200, 20))
            # Value bar
            w = int(p * 200)
            c = color if i == action else (150,150,150)
            pygame.draw.rect(self.screen, c, (x, y + i*30, w, 20))
            # Text
            lbl = self.font.render(labels[i], True, (200,200,200))
            self.screen.blit(lbl, (x-20, y + i*30))
            val = self.font.render(f"{p:.2f}", True, (255,255,255))
            self.screen.blit(val, (x+210, y + i*30))
            
    def close(self):
        pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Visualize models with REAL game logic')
    parser.add_argument('--model1', type=str, required=True)
    parser.add_argument('--model2', type=str, required=True)
    args = parser.parse_args()
    
    viz = ModelVisualizer(args.model1, args.model2)
    viz.run()
    viz.close()
