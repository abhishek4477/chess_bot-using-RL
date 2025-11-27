import pygame
import chess
from chess_env import ChessEnvironment
import time
import os
import numpy as np
from datetime import datetime

class ChessVisualizer:
    def __init__(self, mode='train'):
        pygame.init()
        
        # Constants
        self.WINDOW_SIZE = 800
        self.BOARD_SIZE = 600
        self.SQUARE_SIZE = self.BOARD_SIZE // 8
        self.MARGIN = (self.WINDOW_SIZE - self.BOARD_SIZE) // 2
        self.INFO_HEIGHT = 200
        
        # Colors
        self.WHITE = (255, 255, 255)
        self.GRAY = (128, 128, 128)
        self.BLACK = (0, 0, 0)
        self.RED = (255, 0, 0)
        self.GREEN = (0, 255, 0)
        self.BLUE = (0, 0, 255)
        self.YELLOW = (255, 255, 0)
        self.TEXT_COLOR = (0, 0, 0)
        
        # Create window
        self.screen = pygame.display.set_mode((self.WINDOW_SIZE, self.WINDOW_SIZE + self.INFO_HEIGHT))
        pygame.display.set_caption(f"Chess RL - {'Training' if mode == 'train' else 'Play'} Mode")
        
        # Initialize fonts
        self.font = pygame.font.Font(None, self.SQUARE_SIZE)
        self.info_font = pygame.font.Font(None, 28)  # Slightly larger
        self.title_font = pygame.font.Font(None, 36)  # Even larger for titles
        
        # Training/Game info
        self.mode = mode
        self.episode = 0
        self.moves = 0
        self.reward = 0
        self.epsilon = 1.0
        self.recent_rewards = []
        self.max_recent_rewards = 50
        self.game_start_time = time.time()
        self.move_list = []
        self.last_move = None
        self.winner = None
        self.last_board = None
        
        # Text input for play mode
        self.input_text = ""
        self.input_rect = pygame.Rect(10, self.WINDOW_SIZE + 150, 200, 30)
        self.input_active = False
        self.move_entered = False
        self.input_error = ""
        self.cursor_visible = True
        self.cursor_time = time.time()
        
        # Learning progress metrics
        self.win_rate = 0
        self.avg_game_length = 0
        self.best_reward = float('-inf')
        
        # Event handling
        self.clock = pygame.time.Clock()
        self.should_quit = False
        
        # Pieces and board state
        self.pieces = {}
        self.load_piece_images()
        
        # Create buttons
        self.cancel_button = pygame.Rect(self.WINDOW_SIZE - 100, self.WINDOW_SIZE + 10, 80, 30)
        
        # Click-to-move variables
        self.selected_square = None
        self.valid_moves = []
        self.highlighted_squares = []
        
        # Initial display flag
        self.initial_display_done = False

    def load_piece_images(self):
        """Load chess piece images"""
        try:
            # Define piece mappings for standard chess pieces
            piece_map = {
                'p': ('black_pawn', 'black pawn'),
                'n': ('black_knight', 'black knight'),
                'b': ('black_bishop', 'black bishop'),
                'r': ('black_rook', 'black rook'),
                'q': ('black_queen', 'black queen'),
                'k': ('black_king', 'black king'),
                'P': ('white_pawn', 'white pawn'),
                'N': ('white_knight', 'white knight'),
                'B': ('white_bishop', 'white bishop'),
                'R': ('white_rook', 'white rook'),
                'Q': ('white_queen', 'white queen'),
                'K': ('white_king', 'white king')
            }
            
            # Try different possible image paths
            possible_paths = [
                'pieces',            # Standard directory
                'chess_pieces',      # Alternative directory
                'chess_pieces_PNG',  # Another alternative
                '.',                 # Current directory
            ]
            
            # Try different image formats
            extensions = ['png', 'PNG', 'jpg', 'JPG']
            
            for piece, (filename, piece_name) in piece_map.items():
                image_loaded = False
                
                # Try different image paths and formats
                for path in possible_paths:
                    if image_loaded:
                        break
                        
                    for ext in extensions:
                        try:
                            # Try variations of the filename
                            filenames = [
                                f"{filename}.{ext}",
                                f"{piece}.{ext}",
                                f"{piece.lower()}.{ext}"
                            ]
                            
                            for fname in filenames:
                                image_path = os.path.join(path, fname)
                                if os.path.exists(image_path):
                                    print(f"Loading {image_path}")
                                    image = pygame.image.load(image_path)
                                    # Scale image to fit square with padding
                                    scaled_size = int(self.SQUARE_SIZE * 0.8)  # 80% of square size
                                    scaled_image = pygame.transform.smoothscale(image, (scaled_size, scaled_size))
                                    self.pieces[piece] = scaled_image
                                    image_loaded = True
                                    break
                            
                            if image_loaded:
                                break
                                
                        except Exception as e:
                            print(f"Error loading {piece}: {e}")
                            continue
                
                # Fallback to text rendering if image loading failed
                if not image_loaded:
                    color = self.BLACK if piece.isupper() else self.WHITE
                    text = self.font.render(piece, True, color)
                    text_rect = text.get_rect()
                    # Create a surface with the same size as other pieces
                    surface = pygame.Surface((self.SQUARE_SIZE, self.SQUARE_SIZE), pygame.SRCALPHA)
                    # Center the text
                    surface.blit(text, ((self.SQUARE_SIZE - text_rect.width) // 2,
                                      (self.SQUARE_SIZE - text_rect.height) // 2))
                    self.pieces[piece] = surface
                    print(f"Using text fallback for {piece_name}")
            
            print("Piece loading completed")
            
        except Exception as e:
            print(f"Error in load_piece_images: {e}")
            # Ensure we have at least text representations
            for piece in 'pnbrqkPNBRQK':
                if piece not in self.pieces:
                    color = self.BLACK if piece.isupper() else self.WHITE
                    text = self.font.render(piece, True, color)
                    text_rect = text.get_rect()
                    surface = pygame.Surface((self.SQUARE_SIZE, self.SQUARE_SIZE), pygame.SRCALPHA)
                    surface.blit(text, ((self.SQUARE_SIZE - text_rect.width) // 2,
                                      (self.SQUARE_SIZE - text_rect.height) // 2))
                    self.pieces[piece] = surface
    
    def get_square_from_pos(self, x, y):
        """Convert mouse position to chess square"""
        try:
            if x < self.MARGIN or x >= self.MARGIN + self.BOARD_SIZE or \
               y < self.MARGIN or y >= self.MARGIN + self.BOARD_SIZE:
                return None
            
            file_idx = (x - self.MARGIN) // self.SQUARE_SIZE
            rank_idx = 7 - ((y - self.MARGIN) // self.SQUARE_SIZE)
            
            if 0 <= file_idx <= 7 and 0 <= rank_idx <= 7:
                files = 'abcdefgh'
                return f"{files[file_idx]}{rank_idx + 1}"
            return None
            
        except Exception as e:
            print(f"Error in get_square_from_pos: {e}")
            return None
    
    def get_valid_moves(self, from_square):
        if not self.move_list:
            return []
        return [move for move in self.move_list if move.startswith(from_square)]
    
    def draw_board(self, board):
        """Draw the chess board and pieces"""
        # Draw squares
        for rank in range(8):
            for file in range(8):
                x = self.MARGIN + file * self.SQUARE_SIZE
                y = self.MARGIN + rank * self.SQUARE_SIZE
                square = pygame.Rect(x, y, self.SQUARE_SIZE, self.SQUARE_SIZE)
                color = self.WHITE if (rank + file) % 2 == 0 else self.GRAY
                pygame.draw.rect(self.screen, color, square)
                
                # Draw coordinates
                if rank == 7:  # Draw file letters (a-h) at bottom
                    text = self.info_font.render(chr(file + 97), True, self.BLACK)
                    text_rect = text.get_rect(center=(x + self.SQUARE_SIZE//2, y + self.SQUARE_SIZE + 15))
                    self.screen.blit(text, text_rect)
                if file == 0:  # Draw rank numbers (1-8) on left
                    text = self.info_font.render(str(8 - rank), True, self.BLACK)
                    text_rect = text.get_rect(center=(x - 15, y + self.SQUARE_SIZE//2))
                    self.screen.blit(text, text_rect)

        # Highlight selected square
        if self.selected_square is not None:
            file = chess.square_file(self.selected_square)
            rank = 7 - chess.square_rank(self.selected_square)  # Flip rank for display
            x = self.MARGIN + file * self.SQUARE_SIZE
            y = self.MARGIN + rank * self.SQUARE_SIZE
            highlight = pygame.Surface((self.SQUARE_SIZE, self.SQUARE_SIZE))
            highlight.fill(self.YELLOW)
            highlight.set_alpha(128)  # Semi-transparent
            self.screen.blit(highlight, (x, y))

        # Highlight valid moves
        for to_square in self.valid_moves:
            file = chess.square_file(to_square)
            rank = 7 - chess.square_rank(to_square)  # Flip rank for display
            x = self.MARGIN + file * self.SQUARE_SIZE
            y = self.MARGIN + rank * self.SQUARE_SIZE
            highlight = pygame.Surface((self.SQUARE_SIZE, self.SQUARE_SIZE))
            highlight.fill(self.GREEN)
            highlight.set_alpha(128)  # Semi-transparent
            self.screen.blit(highlight, (x, y))

        # Draw pieces
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                file = chess.square_file(square)
                rank = 7 - chess.square_rank(square)  # Flip rank for display
                x = self.MARGIN + file * self.SQUARE_SIZE
                y = self.MARGIN + rank * self.SQUARE_SIZE
                
                # Try to use image first
                piece_name = piece.symbol().lower()
                if piece_name in self.pieces:
                    img = self.pieces[piece_name]
                    img_rect = img.get_rect(center=(x + self.SQUARE_SIZE//2, y + self.SQUARE_SIZE//2))
                    self.screen.blit(img, img_rect)
                else:
                    # Fallback to text
                    color = self.BLACK if piece.color else self.WHITE
                    text = self.font.render(piece.symbol(), True, color)
                    text_rect = text.get_rect(center=(x + self.SQUARE_SIZE//2, y + self.SQUARE_SIZE//2))
                    self.screen.blit(text, text_rect)

        # Draw board border
        pygame.draw.rect(self.screen, self.BLACK, (
            self.MARGIN - 2,
            self.MARGIN - 2,
            self.BOARD_SIZE + 4,
            self.BOARD_SIZE + 4
        ), 2)

    def draw_info(self):
        """Draw information panel"""
        info_y = self.WINDOW_SIZE + 10
        info_spacing = 28  # Increased spacing
        
        # Draw info panel background
        info_rect = pygame.Rect(0, self.WINDOW_SIZE, self.WINDOW_SIZE, self.INFO_HEIGHT)
        pygame.draw.rect(self.screen, self.GRAY, info_rect)
        
        if self.mode == 'train':
            # Draw training info with new color scheme
            episode_text = self.info_font.render(f"Episode: {self.episode}", True, self.TEXT_COLOR)
            self.screen.blit(episode_text, (10, info_y))
            
            moves_text = self.info_font.render(f"Moves: {self.moves}", True, self.TEXT_COLOR)
            self.screen.blit(moves_text, (200, info_y))
            
            reward_text = self.info_font.render(f"Reward: {self.reward:.2f}", True, self.TEXT_COLOR)
            self.screen.blit(reward_text, (400, info_y))
            
            epsilon_text = self.info_font.render(f"Epsilon: {self.epsilon:.3f}", True, self.TEXT_COLOR)
            self.screen.blit(epsilon_text, (600, info_y))
            
            # Draw learning progress
            progress_y = info_y + info_spacing
            win_rate_text = self.info_font.render(f"Win Rate: {self.win_rate:.1f}%", True, self.GREEN)
            self.screen.blit(win_rate_text, (10, progress_y))
            
            avg_moves_text = self.info_font.render(f"Avg Game Length: {self.avg_game_length:.1f}", True, self.TEXT_COLOR)
            self.screen.blit(avg_moves_text, (200, progress_y))
            
            best_reward_text = self.info_font.render(f"Best Reward: {self.best_reward:.1f}", True, self.BLUE)
            self.screen.blit(best_reward_text, (400, progress_y))
        else:
            # Draw play mode info
            game_time = time.time() - self.game_start_time
            time_text = self.info_font.render(f"Time: {int(game_time)}s", True, self.TEXT_COLOR)
            self.screen.blit(time_text, (10, info_y))
            
            moves_text = self.info_font.render(f"Moves: {self.moves}", True, self.TEXT_COLOR)
            self.screen.blit(moves_text, (200, info_y))
            
            # Show current turn with more emphasis
            if self.moves % 2 == 0:
                turn_text = self.title_font.render("Your Turn (White)", True, self.GREEN)
            else:
                turn_text = self.title_font.render("AI's Turn (Black)", True, self.BLUE)
            self.screen.blit(turn_text, (400, info_y))
            
            # Draw input box and prompt with new styling
            prompt_y = self.WINDOW_SIZE + 120
            prompt_text = self.info_font.render("Enter move (e.g., e2e4):", True, self.TEXT_COLOR)
            self.screen.blit(prompt_text, (10, prompt_y))
            
            # Draw input box with better visibility
            pygame.draw.rect(self.screen, 
                           self.input_active if self.input_active else self.GRAY,
                           self.input_rect)
            pygame.draw.rect(self.screen, self.BLUE, self.input_rect, 2)
            
            # Draw input text with cursor
            if self.input_active:
                if time.time() - self.cursor_time > 0.5:
                    self.cursor_visible = not self.cursor_visible
                    self.cursor_time = time.time()
                display_text = self.input_text + ("│" if self.cursor_visible else "")
            else:
                display_text = self.input_text
            
            text_surface = self.info_font.render(display_text, True, self.TEXT_COLOR)
            self.screen.blit(text_surface, (self.input_rect.x + 5, self.input_rect.y + 5))
            
            # Draw error message if any
            if self.input_error:
                error_text = self.info_font.render(self.input_error, True, self.RED)
                self.screen.blit(error_text, (220, self.WINDOW_SIZE + 150))
        
        # Draw last move for both modes
        if self.last_move:
            move_text = self.info_font.render(f"Last Move: {self.last_move}", True, self.GREEN)
            self.screen.blit(move_text, (10, info_y + 2 * info_spacing))
        
        # Draw mini reward graph in training mode with new styling
        if self.mode == 'train' and self.recent_rewards:
            graph_rect = pygame.Rect(10, info_y + 3 * info_spacing, 300, 50)
            pygame.draw.rect(self.screen, self.GRAY, graph_rect)
            pygame.draw.rect(self.screen, self.BLUE, graph_rect, 1)
            
            if len(self.recent_rewards) > 1:
                min_reward = min(self.recent_rewards)
                max_reward = max(self.recent_rewards)
                range_reward = max_reward - min_reward if max_reward != min_reward else 1
                
                points = []
                for i, r in enumerate(self.recent_rewards):
                    x = graph_rect.left + (i * graph_rect.width / len(self.recent_rewards))
                    y = graph_rect.bottom - ((r - min_reward) / range_reward * graph_rect.height)
                    points.append((x, y))
                
                if len(points) > 1:
                    pygame.draw.lines(self.screen, self.GREEN, False, points, 2)
        
        # Draw cancel button with new styling
        pygame.draw.rect(self.screen, self.RED, self.cancel_button)
        cancel_text = self.info_font.render("Cancel", True, self.WHITE)
        text_rect = cancel_text.get_rect(center=self.cancel_button.center)
        self.screen.blit(cancel_text, text_rect)
        
        # Draw winner if game is over
        if self.winner:
            result_text = self.title_font.render(f"Game Over - {self.winner}!", True, self.BLUE)
            text_rect = result_text.get_rect(center=(self.WINDOW_SIZE // 2, info_y + 3 * info_spacing))
            self.screen.blit(result_text, text_rect)

    def process_events(self, initial=False):
        """Process pygame events"""
        try:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.should_quit = True
                    return True
                
                # Mouse events
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:  # Left click only
                    mouse_pos = event.pos
                    
                    # Check if clicked on input box
                    if self.input_rect.collidepoint(mouse_pos):
                        self.input_active = True
                        self.input_error = ""
                    else:
                        # Check if clicked on board
                        x, y = mouse_pos
                        if (self.MARGIN <= x < self.MARGIN + self.BOARD_SIZE and
                            self.MARGIN <= y < self.MARGIN + self.BOARD_SIZE):
                            clicked_square = self.get_square_from_pos(x, y)
                            if clicked_square is not None:
                                if self.selected_square is None:
                                    # First click - select piece
                                    if self.last_board:
                                        square_idx = chess.parse_square(clicked_square)
                                        piece = self.last_board.piece_at(square_idx)
                                        if piece and piece.color == (self.moves % 2 == 0):  # Only select own pieces
                                            self.selected_square = square_idx
                                            # Get valid moves for the selected piece
                                            self.valid_moves = []
                                            for move in self.last_board.legal_moves:
                                                if move.from_square == square_idx:
                                                    self.valid_moves.append(move.to_square)
                                else:
                                    # Second click - try to make move
                                    to_square = chess.parse_square(clicked_square)
                                    if to_square in self.valid_moves:
                                        # Create UCI move string
                                        from_square_name = chess.square_name(self.selected_square)
                                        to_square_name = chess.square_name(to_square)
                                        self.input_text = from_square_name + to_square_name
                                        self.move_entered = True
                                    self.selected_square = None
                                    self.valid_moves = []
                        elif not self.input_rect.collidepoint(mouse_pos):
                            self.input_active = False
                    
                    # Check cancel button - only if specifically clicking the button
                    if self.cancel_button.collidepoint(mouse_pos):
                        self.should_quit = True
                        return True
                
                # Keyboard events
                if event.type == pygame.KEYDOWN:
                    if self.input_active:
                        if event.key == pygame.K_RETURN:
                            self.move_entered = True
                        elif event.key == pygame.K_BACKSPACE:
                            self.input_text = self.input_text[:-1]
                            self.input_error = ""
                        elif event.key == pygame.K_ESCAPE:
                            self.input_text = ""
                            self.input_error = ""
                        else:
                            if event.unicode.isalnum():  # Only accept alphanumeric characters
                                if len(self.input_text) < 4:  # Limit input length
                                    self.input_text += event.unicode.lower()  # Convert to lowercase
                                self.input_error = ""
            
            return False
            
        except Exception as e:
            print(f"Error in process_events: {e}")
            return False

    def check_move(self):
        """Check if a move has been entered and return it"""
        if self.move_entered and self.input_text:
            move = self.input_text.strip()
            self.input_text = ""
            self.move_entered = False
            self.input_active = True  # Keep input active for next move
            return move
        return None

    def update(self, board, **kwargs):
        """Update the visualization"""
        try:
            if self.should_quit:
                return False
            
            self.last_board = board  # Store the current board for input handling
            
            # Handle initial display differently
            initial = kwargs.get('initial', False)
            if initial and not self.initial_display_done:
                self.should_quit = False
                self.input_active = True
                self.move_entered = False
                self.input_error = ""
                self.initial_display_done = True
                
                # Clear any pending events
                pygame.event.clear()
            
            # Update state based on mode
            if self.mode == 'train':
                self.episode = kwargs.get('episode', self.episode)
                self.epsilon = kwargs.get('epsilon', self.epsilon)
                self.win_rate = kwargs.get('win_rate', self.win_rate)
                self.avg_game_length = kwargs.get('avg_game_length', self.avg_game_length)
                if 'reward' in kwargs:
                    self.reward = kwargs['reward']
                    self.recent_rewards.append(self.reward)
                    if len(self.recent_rewards) > self.max_recent_rewards:
                        self.recent_rewards.pop(0)
                    self.best_reward = max(self.best_reward, self.reward)
            
            # Common updates for both modes
            self.moves = kwargs.get('moves', self.moves)
            if 'last_move' in kwargs:
                self.last_move = kwargs['last_move']
                if self.last_move:
                    self.move_list.append(self.last_move)
            self.winner = kwargs.get('winner', self.winner)
            
            # Clear screen and draw
            self.screen.fill(self.BLACK)
            self.draw_board(board)
            self.draw_info()
            
            try:
                pygame.display.flip()
            except pygame.error as e:
                print(f"Error updating display: {e}")
                return False
            
            # Process events and maintain frame rate
            self.clock.tick(30)
            
            # Handle events differently for initial display
            if initial:
                # Just handle quit events without affecting game state
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.should_quit = True
                        return False
                return True
            else:
                return not self.process_events()
                
        except Exception as e:
            print(f"Error in update: {e}")
            return False

    def reset_game(self):
        """Reset game-specific variables"""
        self.moves = 0
        self.game_start_time = time.time()
        self.move_list = []
        self.last_move = None
        self.winner = None
        self.should_quit = False
        self.input_text = ""
        self.input_active = True  # Start with input active
        self.move_entered = False
        self.input_error = ""
    
    def wait_for_click(self):
        """Wait for a mouse click or quit event"""
        waiting = True
        while waiting and not self.should_quit:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.should_quit = True
                    return False
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:  # Left click
                        if self.cancel_button.collidepoint(event.pos):
                            self.should_quit = True
                            return False
                        waiting = False
            self.clock.tick(30)
        return not self.should_quit
    
    def close(self):
        """Close the visualization window"""
        pygame.quit()
    
    def get_game_duration(self):
        """Get the duration of the current game in seconds"""
        return time.time() - self.game_start_time
    
    def get_move_list(self):
        """Get the list of moves made in the current game"""
        return self.move_list.copy()
    
    def get_user_move(self):
        """Get a move from the user using pygame's event system"""
        self.input_text = ""
        self.input_error = ""
        self.move_entered = False
        self.input_active = True
        self.cursor_visible = True
        self.cursor_time = time.time()
        
        while not self.move_entered and not self.should_quit:
            if not self.update(self.last_board):
                return None
            
            if self.move_entered:
                move = self.input_text.strip()
                self.input_text = ""
                self.input_active = False
                self.input_error = ""
                return move
            
            self.clock.tick(30)
        
        return None