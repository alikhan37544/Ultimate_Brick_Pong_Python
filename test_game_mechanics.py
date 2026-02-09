"""
Test script for verifying Game Mechanics in the isolated GameState wrapper
"""
import sys
import unittest
from game.game_state import GameState, GAME_WIDTH, SCREEN_HEIGHT

class TestGameMechanics(unittest.TestCase):
    def setUp(self):
        self.game = GameState()
        
    def test_initial_state(self):
        print("\nTesting Initial State...")
        self.assertEqual(len(self.game.balls), 2, "Should start with 2 balls")
        # Check scores
        self.assertEqual(self.game.score, 0)
        self.assertEqual(self.game.player_balls_lost, 0)
        
    def test_scoring_logic(self):
        print("Testing Scoring Logic...")
        # Simulate hitting a Type 1 brick (1 point)
        self.game.player_brick_stats[1] = 1
        score = self.game.calculate_score()
        self.assertEqual(score, 1, f"Score should be 1, got {score}")
        
        # Simulate hitting a Type 4 brick (10 points)
        self.game.player_brick_stats[4] = 1
        score = self.game.calculate_score()
        self.assertEqual(score, 11, f"Score should be 11, got {score}")
        
    def test_ball_loss_penalty(self):
        print("Testing Ball Loss Penalty...")
        # Add some points first
        self.game.player_brick_stats[4] = 2 # 20 points
        
        # Lose 1 ball (Penalty: 6-1 = 5)
        self.game.player_balls_lost = 1
        score = self.game.calculate_score()
        expected = 20 - 5
        self.assertEqual(score, expected, f"Score should be {expected}, got {score}")
        
        # Lose 2nd ball (Penalty: 5 + (6-2) = 9)
        self.game.player_balls_lost = 2
        score = self.game.calculate_score()
        expected = 20 - 9
        self.assertEqual(score, expected, f"Score should be {expected}, got {score}")
        
    def test_game_over(self):
        print("Testing Game Over...")
        self.game.player_balls_lost = 5
        # Run a step
        reward, terminated, info = self.game.step(1)
        self.assertTrue(terminated, "Game should terminate when 5 balls lost")
        self.assertTrue(self.game.game_over, "GameState.game_over should be True")
        
    def test_level_progression(self):
        print("Testing Level Progression...")
        # Clear all bricks
        self.game.bricks = []
        reward, terminated, info = self.game.step(1)
        self.assertTrue(self.game.level_complete, "Level should be complete when bricks empty")
        self.assertTrue(terminated, "Episode should terminate on level complete")
        print(f"Reward on level complete: {reward}")
        self.assertGreater(reward, 50, "Should get big reward for level complete")

if __name__ == '__main__':
    unittest.main()
