import random

class TicTacToe:
    def __init__(self):
        self.q_table = {}
        self.epsilon = 0.1
        self.alpha = 0.5
        self.gamma = 0.9
    
    def get_state(self, board):
        return tuple(board)
    
    def get_actions(self, board):
        return [i for i, spot in enumerate(board) if spot == ' ']
    
    def choose_action(self, board):
        state = self.get_state(board)
        if random.random() < self.epsilon:
            return random.choice(self.get_actions(board))
        
        q_values = [self.q_table.get((state, action), 0) for action in self.get_actions(board)]
        max_q = max(q_values)
        best_actions = [action for action, q in zip(self.get_actions(board), q_values) if q == max_q]
        return random.choice(best_actions)
    
    def update_q(self, board, action, reward, next_board):
        state = self.get_state(board)
        next_state = self.get_state(next_board)
        
        current_q = self.q_table.get((state, action), 0)
        next_max = max([self.q_table.get((next_state, a), 0) for a in self.get_actions(next_board)] or [0])
        
        self.q_table[(state, action)] = current_q + self.alpha * (reward + self.gamma * next_max - current_q)
    
    def check_winner(self, board):
        wins = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
        for a,b,c in wins:
            if board[a] == board[b] == board[c] != ' ':
                return board[a]
        return None if ' ' in board else 'Tie'

# Training example
if __name__ == "__main__":
    agent = TicTacToe()
    # Training loop would go here
    print("Tic Tac Toe Q-learning agent ready!")