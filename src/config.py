# src/config.py

class Config:
    # --- Environment ---
    ENV_NAME = "LunarLander-v2"
    
    # --- DQN Agent Hyperparameters ---
    BUFFER_SIZE = int(1e5)  # Replay buffer size
    BATCH_SIZE = 64         # Minibatch size
    GAMMA = 0.99            # Discount factor
    TAU = 1e-3              # For soft update of target parameters
    LR = 5e-4               # Learning rate 
    UPDATE_EVERY = 4        # How often to update the network

    # --- QNetwork Architecture ---
    FC1_UNITS = 64
    FC2_UNITS = 64
    
    # --- Training ---
    NUM_EPISODES = 2000
    MAX_T = 1000 # Max number of timesteps per episode
    
    # --- Epsilon-Greedy Policy ---
    EPS_START = 1.0
    EPS_END = 0.01
    EPS_DECAY = 0.995