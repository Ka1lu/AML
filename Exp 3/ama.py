import random

Q = {}
alpha, gamma, eps = 0.5, 0.9, 0.2

def winner(s):
    for a,b,c in [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]:
        if s[a]==s[b]==s[c] and s[a]!=' ': return s[a]
    return None

def reward(s, p):
    w = winner(s)
    if w == p: return 1
    if w and w != p: return -1
    if ' ' not in s: return 0.5
    return 0

for _ in range(30000):
    s, p = ' '*9, 'X'
    while True:
        moves = [i for i,v in enumerate(s) if v==' ']
        a = random.choice(moves) if random.random()<eps else max(moves, key=lambda x: Q.get((s,x),0))
        s2 = s[:a]+p+s[a+1:]
        r = reward(s2,p)
        next_moves = [i for i,v in enumerate(s2) if v==' ']
        best_next = max([Q.get((s2,m),0) for m in next_moves], default=0)
        Q[(s,a)] = Q.get((s,a),0) + alpha*(r + gamma*best_next - Q.get((s,a),0))
        if r!=0 or ' ' not in s2: break
        s = s2

print("Training done! Q-size:", len(Q))

s = ' '*9
while True:
    print('\n'.join([s[i:i+3] for i in range(0,9,3)]))
    move = int(input("Your move (0-8): "))
    s = s[:move]+'O'+s[move+1:]
    if winner(s) or ' ' not in s: break
    moves = [i for i,v in enumerate(s) if v==' ']
    best = max(moves, key=lambda x: Q.get((s,x),0))
    s = s[:best]+'X'+s[best+1:]
    if winner(s) or ' ' not in s: break

print('\n'.join([s[i:i+3] for i in range(0,9,3)]))
print("Winner:", winner(s) or "Draw")