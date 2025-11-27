import pandas as pd
import os
from datetime import datetime

class GameLogger:
    def __init__(self):
        # Create data directories if they don't exist
        os.makedirs('game_data', exist_ok=True)
        
        # Initialize CSV files if they don't exist
        self.training_log_path = 'game_data/training_games.csv'
        self.play_log_path = 'game_data/human_vs_ai_games.csv'
        
        # Create training games log
        if not os.path.exists(self.training_log_path):
            pd.DataFrame(columns=[
                'episode', 'timestamp', 'duration_seconds', 'total_moves',
                'winner', 'final_reward', 'moves_history', 'epsilon'
            ]).to_csv(self.training_log_path, index=False)
        
        # Create human vs AI games log
        if not os.path.exists(self.play_log_path):
            pd.DataFrame(columns=[
                'game_id', 'timestamp', 'duration_seconds', 'total_moves',
                'winner', 'moves_history', 'model_version'
            ]).to_csv(self.play_log_path, index=False)
    
    def log_training_game(self, episode, duration, moves, winner, reward, moves_history, epsilon):
        """Log a training game to CSV"""
        new_row = pd.DataFrame([{
            'episode': episode,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'duration_seconds': duration,
            'total_moves': moves,
            'winner': winner,
            'final_reward': reward,
            'moves_history': ' '.join(moves_history),
            'epsilon': epsilon
        }])
        
        new_row.to_csv(self.training_log_path, mode='a', header=False, index=False)
    
    def log_play_game(self, moves, winner, duration, model_version="latest"):
        """Log a human vs AI game to CSV"""
        # Get the next game ID
        if os.path.exists(self.play_log_path):
            df = pd.read_csv(self.play_log_path)
            game_id = len(df) + 1
        else:
            game_id = 1
        
        new_row = pd.DataFrame([{
            'game_id': game_id,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'duration_seconds': duration,
            'total_moves': len(moves),
            'winner': winner,
            'moves_history': ' '.join(moves),
            'model_version': model_version
        }])
        
        new_row.to_csv(self.play_log_path, mode='a', header=False, index=False)
    
    def get_training_stats(self):
        """Get training statistics for visualization"""
        if os.path.exists(self.training_log_path):
            df = pd.read_csv(self.training_log_path)
            return {
                'total_games': len(df),
                'avg_duration': df['duration_seconds'].mean(),
                'avg_moves': df['total_moves'].mean(),
                'win_rates': df['winner'].value_counts(normalize=True).to_dict(),
                'recent_rewards': df['final_reward'].tail(100).tolist()
            }
        return None 