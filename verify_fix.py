
import sys
import os

# Ensure the current directory is in the path
sys.path.append(os.getcwd())

try:
    from game.multi_brick import PowerUp, Paddle, Ball
    print("Successfully imported game.multi_brick")
except ImportError as e:
    print(f"Failed to import game.multi_brick: {e}")
    sys.exit(1)
except SyntaxError as e:
    print(f"SyntaxError in game.multi_brick: {e}")
    sys.exit(1)

def verify_powerup_apply():
    print("Verifying PowerUp.apply()...")
    
    # Create dummy objects
    p_paddle = Paddle(100, 100)
    ai_paddle = Paddle(100, 100)
    balls = [Ball(150, 150, 1)]
    
    # Create a powerup
    powerup = PowerUp(120, 120)
    
    # Test 1: Calling apply WITHOUT arguments (should rely on global fallback we added)
    print("Test 1: Calling apply() without optional args...")
    try:
        powerup.apply(p_paddle, ai_paddle, balls, "player")
        print("  SUCCESS: apply() worked without optional args (fallback used)")
    except Exception as e:
        print(f"  FAILURE: apply() failed without optional args: {e}")
        # raise e # Don't raise, we want to see if implicit globals work if set

    # Test 2: Calling apply WITH arguments (explicit passing)
    print("Test 2: Calling apply() with explicit args...")
    try:
        effects = []
        p_stats = {}
        ai_stats = {}
        powerup.apply(p_paddle, ai_paddle, balls, "player", effects, p_stats, ai_stats)
        print("  SUCCESS: apply() worked with explicit args")
        print(f"  Effects list size: {len(effects)}")
        # Check if text effect was added
        if len(effects) > 0 and effects[0].get('type') == 'text':
             print("  SUCCESS: Text effect was added correctly")
        else:
             print("  WARNING: Text effect not found in effects list")
             
    except Exception as e:
        print(f"  FAILURE: apply() failed with explicit args: {e}")
        raise e

if __name__ == "__main__":
    verify_powerup_apply()
    print("\nVerification script finished.")
