import torch
import sys
import chess
from torch.serialization import add_safe_globals

# Add chess.Move to safe globals
add_safe_globals([chess.Move])

def view_checkpoint(filename):
    try:
        # Load the checkpoint with weights_only=False
        checkpoint = torch.load(filename, weights_only=False)
        
        print(f"\nCheckpoint Contents for {filename}:")
        print("-" * 50)
        
        # Display basic training statistics
        print("\nTraining Statistics:")
        print(f"Games Played: {checkpoint['games_played']}")
        print(f"Current Epsilon: {checkpoint['epsilon']:.4f}")
        
        # Display reward statistics
        if 'training_rewards' in checkpoint:
            rewards = checkpoint['training_rewards']
            if rewards:
                print(f"\nReward Statistics:")
                print(f"Total Games with Rewards: {len(rewards)}")
                print(f"Average Reward: {sum(rewards) / len(rewards):.2f}")
                print(f"Best Reward: {max(rewards):.2f}")
                print(f"Recent Rewards: {rewards[-5:]}") # Show last 5 rewards
        
        # Display model architecture
        if 'model_state' in checkpoint:
            print("\nModel Architecture:")
            for key, tensor in checkpoint['model_state'].items():
                print(f"{key}: Shape {tensor.shape}")
        
        # Display memory size
        if 'memory' in checkpoint:
            print(f"\nExperience Memory Size: {len(checkpoint['memory'])} entries")
        
    except Exception as e:
        print(f"Error loading checkpoint: {e}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python view_checkpoint.py <checkpoint_file.pth>")
    else:
        view_checkpoint(sys.argv[1]) 