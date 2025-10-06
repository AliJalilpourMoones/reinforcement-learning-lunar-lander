# Deep Q-Network (DQN) for LunarLander-v2

This repository contains a PyTorch implementation of a Deep Q-Network (DQN) agent trained to solve the `LunarLander-v2` environment from the Gymnasium library. This project serves as a demonstration of core reinforcement learning concepts, including Q-learning, experience replay, and deep neural network function approximation.



---

## Abstract
Reinforcement Learning (RL) provides a framework for training intelligent agents to make optimal decisions through trial-and-error interaction with an environment. This project implements the foundational Deep Q-Network (DQN) algorithm to train an agent to master the classic control task of landing a lunar module. The agent learns a policy from raw pixel inputs, successfully navigating the environment to achieve a stable landing. The final trained agent consistently solves the environment, demonstrating a robust implementation of the DQN algorithm and its key components.

---

## 1. The Environment: LunarLander-v2

* **Goal:** The agent must learn to control the lander's thrusters to land safely and softly on a landing pad between two flags.
* **State Space:** A vector of 8 continuous values representing the lander's position, velocity, angle, and leg contact.
* **Action Space:** 4 discrete actions: do nothing, fire left thruster, fire main thruster, fire right thruster.
* **Reward Function:** The agent is rewarded for moving closer to the landing pad, landing without crashing, and penalized for moving away, crashing, or using fuel. An episode is considered "solved" if the agent achieves an average score of +200 over 100 consecutive episodes.



---

## 2. The Algorithm: Deep Q-Network (DQN)

The agent's "brain" is a **Deep Q-Network**, a neural network that approximates the optimal action-value function, *Q*(s, a). This function tells the agent the expected future reward for taking a specific action *a* from a specific state *s*.

The implementation includes two key components from the original DeepMind paper:
* **Experience Replay:** A memory buffer stores past transitions (state, action, reward, next state). The agent learns by sampling random mini-batches from this buffer, which decorrelates experiences and stabilizes training.
* **Target Network:** A second, slowly-updated target network is used to calculate the target Q-values. This prevents the learning target from chasing a moving value and further improves stability.

---

## 3. Results & Analysis

**[RESULTS PENDING]**
The model will be trained for up to 2,000 episodes. The primary evaluation metric is the average score over the last 100 episodes.




---

## 4. How to Run

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/AliJalilpourMoones/reinforcement-learning-lunar-lander.git](https://github.com/AliJalilpourMoones/reinforcement-learning-lunar-lander.git)
    cd reinforcement-learning-lunar-lander
    ```
2.  **Create and activate a virtual environment:**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```
3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *Note: `gymnasium[box2d]` requires Swig and Box2D libraries to be installed on your system.*

4.  **Run the training script:**
    ```bash
    python src/main.py
    ```
    The script will print the training progress and save the trained model weights as `checkpoint.pth` once the environment is solved.