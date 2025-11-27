from chess_rl import ChessRL

def main():
    # Create the agent
    agent = ChessRL()
    
    # Load the latest checkpoint
    if agent.load_progress("chess_rl_autosave_13"):
        print("Successfully loaded latest checkpoint!")
        print("Starting game...")
        # Start the game
        agent.play_against_human()
    else:
        print("Failed to load checkpoint. Please make sure the checkpoint file exists.")

if __name__ == "__main__":
    main() 