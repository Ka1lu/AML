import tensorflow as tf
import numpy as np
import random

# Winning combinations
W = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6)
]

# Encode board state
def encode(board):
    return sum(v * 3**i for i, v in enumerate(board))

# Available moves
def available_moves(board):
    return [i for i, v in enumerate(board) if v == 0]

# Check winner
def winner(board, player):
    return any(all(board[x] == player for x in s) for s in W)

# Show board
def show(board):    
    print("\n".join(" | ".join({0: ' ', 1: 'X', 2: 'O'}[board[i + j]] for j in range(3)) for i in (0, 3, 6)))
    print("-----------")

# Initialize Q-table
Q = tf.Variable(tf.zeros([3**9, 9], tf.float32))
alpha, gamma, epsilon = 0.1, 0.9, 0.2  # Parameters

# Training
for episode in range(4000):
    board = [0] * 9
    if episode % 1000 == 0:
        print(f"Training episode {episode}/4000")
    
    while True:
        state = encode(board)
        actions = available_moves(board)
        if not actions:
            break

        # ε-greedy policy
        if random.random() < epsilon:
            move = random.choice(actions)
        else:
            q_values = Q[state].numpy()
            # Only consider valid moves
            valid_q_values = [(q_values[i], i) for i in actions]
            move = max(valid_q_values)[1]
        
        board[move] = 1

        if winner(board, 1):
            reward, done = 1, True
        elif not available_moves(board):
            reward, done = 0, True
        else:
            # Opponent (random player) makes move
            opponent_actions = available_moves(board)
            if opponent_actions:
                board[random.choice(opponent_actions)] = 2
            
            if winner(board, 2):
                reward, done = -1, True
            elif not available_moves(board):
                reward, done = 0, True
            else:
                reward, done = 0, False

        # Q-learning update
        next_state = encode(board)
        if done:
            target = reward
        else:
            target = reward + gamma * tf.reduce_max(Q[next_state])
        
        # Update Q-table
        current_q = Q[state, move]
        new_q = current_q + alpha * (target - current_q)
        Q[state, move].assign(new_q)

        if done:
            break

print("✅ Training complete!")

# Play against AI
board = [0] * 9
print("Your move (0–8):")
show(board)

while True:
    try:
        move = int(input())
        assert move in available_moves(board)
    except:
        print("❌ Invalid move! Try again.")
        continue

    board[move] = 2
    if winner(board, 2):
        show(board)
        print("🎉 You win!")
        break

    if not available_moves(board):
        show(board)
        print("It's a draw!")
        break

    state = encode(board)
    # Get Q-values for current state and select best valid move
    q_values = Q[state].numpy()
    best_move = -1
    best_q = -float('inf')
    
    for move in available_moves(board):
        if q_values[move] > best_q:
            best_q = q_values[move]
            best_move = move
    
    ai_move = best_move
    board[ai_move] = 1

    print("\nAI move:")
    show(board)

    if winner(board, 1):
        print("😎 AI wins!")
        break
    if not available_moves(board):
        print("It's a draw!")
        break