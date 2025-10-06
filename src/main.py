# src/main.py

import gymnasium as gym
from collections import deque
import torch
import numpy as np
from tqdm import tqdm

# Import from our other project files
from config import Config
from dqn_agent import DQNAgent

def train_agent():
    config = Config()
    
    # --- 1. Initialize the Environment and Agent ---
    env = gym.make(config.ENV_NAME)
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    agent = DQNAgent(state_size=state_size, action_size=action_size, seed=0)
    
    # --- 2. Run the Training Loop ---
    scores = []
    scores_window = deque(maxlen=100)
    eps = config.EPS_START
    
    print("Starting training...")
    pbar = tqdm(range(1, config.NUM_EPISODES + 1))
    for i_episode in pbar:
        state, _ = env.reset()
        score = 0
        for t in range(config.MAX_T):
            action = agent.act(state, eps)
            next_state, reward, done, _, _ = env.step(action)
            agent.step(state, action, reward, next_state, done)
            state = next_state
            score += reward
            if done:
                break 
        
        scores_window.append(score)
        scores.append(score)
        eps = max(config.EPS_END, config.EPS_DECAY * eps)
        
        # Update progress bar
        pbar.set_postfix({"Avg Score (Last 100)": f"{np.mean(scores_window):.2f}"})
        
        if np.mean(scores_window) >= 200.0:
            print(f'\nEnvironment solved in {i_episode-100:d} episodes!\tAverage Score: {np.mean(scores_window):.2f}')
            torch.save(agent.qnetwork_local.state_dict(), 'checkpoint.pth')
            break
            
    print("\nTraining complete.")
    # In a real run, you would also want to save plots of the scores, etc.

if __name__ == "__main__":
    train_agent()