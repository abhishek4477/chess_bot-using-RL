import tkinter as tk
from tkinter import ttk, messagebox
import threading
from chess_rl import ChessRL
import os
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import time

class ModernTheme:
    # Forest-themed color scheme
    PRIMARY = "#1b4332"      # Deep forest green
    SECONDARY = "#2d6a4f"    # Medium forest green
    ACCENT = "#40916c"       # Sage green
    SUCCESS = "#95d5b2"      # Light mint green
    WARNING = "#b7e4c7"      # Very light sage
    DANGER = "#d8f3dc"       # Pale mint
    TEXT_LIGHT = "#081c15"   # Almost black for text
    TEXT_DARK = "#000000"    # Pure black for important text
    BG_LIGHT = "#d8f3dc"     # Very light mint
    BG_DARK = "#1b4332"      # Deep forest green

    @classmethod
    def apply(cls, root):
        style = ttk.Style()
        
        # Configure main theme
        style.configure(".",
            background=cls.BG_LIGHT,
            foreground=cls.TEXT_DARK,
            font=("Segoe UI", 10)
        )
        
        # Custom button styles
        style.configure("Primary.TButton",
            background=cls.PRIMARY,
            foreground=cls.TEXT_LIGHT,
            padding=10,
            font=("Segoe UI", 10, "bold")
        )
        
        style.configure("Success.TButton",
            background=cls.SUCCESS,
            foreground=cls.TEXT_LIGHT,
            padding=10
        )
        
        style.configure("Danger.TButton",
            background=cls.DANGER,
            foreground=cls.TEXT_LIGHT,
            padding=10
        )
        
        # Label styles
        style.configure("Title.TLabel",
            font=("Segoe UI", 14, "bold"),
            foreground=cls.PRIMARY,
            padding=10
        )
        
        style.configure("Subtitle.TLabel",
            font=("Segoe UI", 12),
            foreground=cls.SECONDARY,
            padding=5
        )
        
        style.configure("Status.TLabel",
            font=("Segoe UI", 11, "bold"),
            foreground=cls.ACCENT,
            padding=5
        )
        
        # Frame styles
        style.configure("Card.TFrame",
            background=cls.BG_LIGHT,
            relief="raised",
            borderwidth=1
        )
        
        # Notebook style
        style.configure("TNotebook",
            background=cls.BG_LIGHT,
            tabmargins=[2, 5, 2, 0]
        )
        
        style.configure("TNotebook.Tab",
            background=cls.BG_LIGHT,
            foreground=cls.TEXT_DARK,
            padding=[15, 5],
            font=("Segoe UI", 10)
        )
        
        # Progress bar style
        style.configure("Modern.Horizontal.TProgressbar",
            background=cls.ACCENT,
            troughcolor=cls.BG_LIGHT,
            bordercolor=cls.BG_LIGHT,
            lightcolor=cls.ACCENT,
            darkcolor=cls.ACCENT
        )

class ChessRLGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Chess RL Interface")
        self.root.geometry("1000x800")
        self.root.configure(bg=ModernTheme.BG_LIGHT)
        
        # Add exit handler
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # Initialize control variables
        self.running = True
        self.training_thread = None
        self.is_training = False
        
        # Apply modern theme
        ModernTheme.apply(self.root)
        
        # Initialize the agent
        self.agent = ChessRL()
        
        # Create main notebook
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(expand=True, fill='both', padx=20, pady=20)
        
        # Create tabs
        self.create_training_tab()
        self.create_play_tab()
        self.create_stats_tab()
    
    def on_closing(self):
        """Handle window closing event"""
        if messagebox.askokcancel("Quit", "Do you want to quit?"):
            self.running = False
            self.stop_training()  # Stop any ongoing training
            
            # Close any open visualizer windows
            if hasattr(self.agent, 'visualizer') and self.agent.visualizer:
                try:
                    self.agent.visualizer.close()
                except:
                    pass
            
            # Destroy the main window and exit
            self.root.destroy()
            os._exit(0)  # Force exit all threads
    
    def create_training_tab(self):
        training_frame = ttk.Frame(self.notebook, style="Card.TFrame")
        self.notebook.add(training_frame, text='Training')
        
        # Title
        title = ttk.Label(training_frame, 
                         text="Training Control Center",
                         style="Title.TLabel")
        title.pack(pady=20)
        
        # Main content frame with two columns
        content_frame = ttk.Frame(training_frame)
        content_frame.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Left column - Controls
        left_frame = ttk.LabelFrame(content_frame, text='Training Parameters', padding=15)
        left_frame.pack(side='left', fill='both', expand=True, padx=10)
        
        # Episodes input with modern styling
        episodes_frame = ttk.Frame(left_frame)
        episodes_frame.pack(fill='x', pady=5)
        ttk.Label(episodes_frame, text='Number of Episodes:', style="Subtitle.TLabel").pack(side='left')
        self.episodes_var = tk.StringVar(value='1000')
        episodes_entry = ttk.Entry(episodes_frame, textvariable=self.episodes_var, width=15)
        episodes_entry.pack(side='right')
        
        # Delay input
        delay_frame = ttk.Frame(left_frame)
        delay_frame.pack(fill='x', pady=5)
        ttk.Label(delay_frame, text='Visualization Delay (s):', style="Subtitle.TLabel").pack(side='left')
        self.delay_var = tk.StringVar(value='0.1')
        delay_entry = ttk.Entry(delay_frame, textvariable=self.delay_var, width=15)
        delay_entry.pack(side='right')
        
        # Visualization toggle
        self.visualize_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(left_frame, 
                       text='Enable Visualization',
                       variable=self.visualize_var,
                       style="TCheckbutton").pack(pady=10)
        
        # Control buttons
        buttons_frame = ttk.Frame(left_frame)
        buttons_frame.pack(fill='x', pady=20)
        
        ttk.Button(buttons_frame, 
                  text='Start Training',
                  command=self.start_training,
                  style="Success.TButton").pack(side='left', padx=5, expand=True)
        
        ttk.Button(buttons_frame,
                  text='Resume Training',
                  command=self.resume_training,
                  style="Primary.TButton").pack(side='left', padx=5, expand=True)
        
        ttk.Button(buttons_frame,
                  text='Stop Training',
                  command=self.stop_training,
                  style="Danger.TButton").pack(side='left', padx=5, expand=True)
        
        # Right column - Progress
        right_frame = ttk.LabelFrame(content_frame, text='Training Progress', padding=15)
        right_frame.pack(side='right', fill='both', expand=True, padx=10)
        
        # Status indicator
        self.status_var = tk.StringVar(value='Ready')
        status_label = ttk.Label(right_frame,
                               textvariable=self.status_var,
                               style="Status.TLabel")
        status_label.pack(pady=10)
        
        # Progress variables
        self.episode_var = tk.StringVar(value='Episode: 0')
        self.reward_var = tk.StringVar(value='Current Reward: 0.0')
        self.epsilon_var = tk.StringVar(value='Epsilon: 1.0')
        self.win_rate_var = tk.StringVar(value='Win Rate: 0.0%')
        
        # Progress indicators with modern styling
        for var in [self.episode_var, self.reward_var, self.epsilon_var, self.win_rate_var]:
            ttk.Label(right_frame,
                     textvariable=var,
                     style="Subtitle.TLabel").pack(pady=5)
        
        # Add a progress bar
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(right_frame,
                                          style="Modern.Horizontal.TProgressbar",
                                          variable=self.progress_var,
                                          mode='determinate',
                                          length=200)
        self.progress_bar.pack(pady=20)
    
    def create_play_tab(self):
        play_frame = ttk.Frame(self.notebook, style="Card.TFrame")
        self.notebook.add(play_frame, text='Play')
        
        # Title
        title = ttk.Label(play_frame,
                         text="Play Against AI",
                         style="Title.TLabel")
        title.pack(pady=20)
        
        # Main content
        content_frame = ttk.Frame(play_frame)
        content_frame.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Game controls
        controls_frame = ttk.LabelFrame(content_frame, text='Game Controls', padding=15)
        controls_frame.pack(fill='x', pady=10)
        
        ttk.Button(controls_frame,
                  text='Start New Game',
                  command=self.start_game,
                  style="Success.TButton").pack(pady=10)
        
        ttk.Label(controls_frame,
                 text='Use the game window to play.\nYou can enter moves by clicking or typing.',
                 style="Subtitle.TLabel").pack(pady=10)
        
        # Model selection
        model_frame = ttk.LabelFrame(content_frame, text='Load Model', padding=15)
        model_frame.pack(fill='x', pady=10)
        
        checkpoints = [f for f in os.listdir('.') if f.endswith('.pth')]
        self.checkpoint_var = tk.StringVar(value=checkpoints[0] if checkpoints else '')
        
        if checkpoints:
            ttk.Label(model_frame,
                     text='Select checkpoint:',
                     style="Subtitle.TLabel").pack(pady=5)
            
            checkpoint_combo = ttk.Combobox(model_frame,
                                          textvariable=self.checkpoint_var,
                                          values=checkpoints,
                                          state='readonly',
                                          width=40)
            checkpoint_combo.pack(pady=5)
            
            ttk.Button(model_frame,
                      text='Load Selected Model',
                      command=self.load_model,
                      style="Primary.TButton").pack(pady=10)
        else:
            ttk.Label(model_frame,
                     text='No checkpoints available.\nTrain the model first.',
                     style="Subtitle.TLabel").pack(pady=10)
    
    def create_stats_tab(self):
        stats_frame = ttk.Frame(self.notebook, style="Card.TFrame")
        self.notebook.add(stats_frame, text='Statistics')
        
        # Title
        title = ttk.Label(stats_frame,
                         text="Training Statistics",
                         style="Title.TLabel")
        title.pack(pady=20)
        
        # Matplotlib figure with custom styling
        plt.style.use('bmh')  # Using 'bmh' style instead of 'seaborn'
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 10))
        self.fig.patch.set_facecolor(ModernTheme.BG_LIGHT)  # Set figure background color
        
        # Set background color for both subplots
        for ax in [self.ax1, self.ax2]:
            ax.set_facecolor(ModernTheme.BG_LIGHT)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=stats_frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True, padx=20)
        
        # Initialize plots
        self.update_plots()
        
        # Refresh button
        ttk.Button(stats_frame,
                  text='Refresh Plots',
                  command=self.update_plots,
                  style="Primary.TButton").pack(pady=10)
    
    def update_plots(self):
        self.ax1.clear()
        self.ax2.clear()
        
        # Set background color for both subplots
        for ax in [self.ax1, self.ax2]:
            ax.set_facecolor(ModernTheme.BG_LIGHT)
        
        if self.agent.training_rewards:
            # Plot with custom styling
            self.ax1.plot(self.agent.training_rewards,
                         color=ModernTheme.ACCENT,
                         linewidth=2,
                         label='Reward per Episode')
            self.ax1.set_title('Training Rewards',
                             fontsize=12,
                             pad=15,
                             color=ModernTheme.PRIMARY)
            self.ax1.set_xlabel('Episode', color=ModernTheme.SECONDARY)
            self.ax1.set_ylabel('Reward', color=ModernTheme.SECONDARY)
            self.ax1.grid(True, alpha=0.2)
            self.ax1.legend()
            
            # Moving average plot
            window_size = min(100, len(self.agent.training_rewards))
            moving_avg = np.convolve(self.agent.training_rewards,
                                   np.ones(window_size)/window_size,
                                   mode='valid')
            
            self.ax2.plot(moving_avg,
                         color=ModernTheme.SUCCESS,
                         linewidth=2,
                         label=f'Moving Average (Window: {window_size})')
            self.ax2.set_title('Training Progress',
                             fontsize=12,
                             pad=15,
                             color=ModernTheme.PRIMARY)
            self.ax2.set_xlabel('Episode', color=ModernTheme.SECONDARY)
            self.ax2.set_ylabel('Average Reward', color=ModernTheme.SECONDARY)
            self.ax2.grid(True, alpha=0.2)
            self.ax2.legend()
            
            # Set tick colors
            for ax in [self.ax1, self.ax2]:
                ax.tick_params(colors=ModernTheme.SECONDARY)
                for spine in ax.spines.values():
                    spine.set_color(ModernTheme.SECONDARY)
        else:
            for ax in [self.ax1, self.ax2]:
                ax.text(0.5, 0.5,
                       'No training data available\nStart training to see statistics',
                       horizontalalignment='center',
                       verticalalignment='center',
                       fontsize=12,
                       color=ModernTheme.TEXT_DARK)
        
        self.fig.tight_layout()
        self.canvas.draw()
    
    def start_training(self):
        if self.is_training:
            messagebox.showwarning("Warning", "Training is already in progress!")
            return
        
        try:
            episodes = int(self.episodes_var.get())
            delay = float(self.delay_var.get())
        except ValueError:
            messagebox.showerror("Error", "Please enter valid numbers for episodes and delay.")
            return
        
        self.is_training = True
        self.status_var.set('Training in progress...')
        
        # Start training in a separate thread
        self.training_thread = threading.Thread(
            target=self.run_training,
            args=(episodes, self.visualize_var.get(), delay)
        )
        self.training_thread.start()
        
        # Start progress update
        self.root.after(1000, self.update_training_progress)
    
    def resume_training(self):
        if not self.agent.load_progress():
            messagebox.showerror("Error", "No checkpoint found to resume from.")
            return
        
        self.start_training()
    
    def stop_training(self):
        """Stop training and clean up"""
        if not self.is_training:
            return
            
        self.is_training = False
        self.status_var.set('Stopping training...')
        
        # Save progress before stopping
        try:
            self.agent.save_progress()
        except:
            pass
            
        # If visualizer is open, close it
        if hasattr(self.agent, 'visualizer') and self.agent.visualizer:
            try:
                self.agent.visualizer.close()
            except:
                pass
    
    def run_training(self, episodes, visualize, delay):
        try:
            self.agent.learn(episodes, visualize=visualize, delay=delay)
        finally:
            self.is_training = False
            self.status_var.set('Training completed')
    
    def update_training_progress(self):
        if self.is_training:
            self.episode_var.set(f'Episode: {self.agent.games_played}')
            if self.agent.training_rewards:
                self.reward_var.set(f'Current Reward: {self.agent.training_rewards[-1]:.2f}')
            self.epsilon_var.set(f'Epsilon: {self.agent.epsilon:.4f}')
            if self.agent.total_games > 0:
                win_rate = (self.agent.total_wins / self.agent.total_games) * 100
                self.win_rate_var.set(f'Win Rate: {win_rate:.1f}%')
            
            # Schedule next update
            self.root.after(1000, self.update_training_progress)
    
    def start_game(self):
        if self.is_training:
            messagebox.showwarning("Warning", "Please stop training first!")
            return
        
        # Start game in a separate thread to keep UI responsive
        game_thread = threading.Thread(target=self.agent.play_against_human)
        game_thread.start()
    
    def load_model(self):
        checkpoint = self.checkpoint_var.get()
        if checkpoint:
            if self.agent.load_progress(checkpoint[:-4]):  # Remove .pth extension
                messagebox.showinfo("Success", f"Model loaded from {checkpoint}")
            else:
                messagebox.showerror("Error", "Failed to load model")
    
    def run(self):
        """Run the GUI with proper exit handling"""
        try:
            while self.running:
                self.root.update()
                time.sleep(0.1)  # Small delay to prevent high CPU usage
        except tk.TclError:  # Handle case when window is closed
            pass
        finally:
            if self.running:  # If we haven't already cleaned up
                self.on_closing()

if __name__ == "__main__":
    gui = ChessRLGUI()
    gui.run() 