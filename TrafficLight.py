import numpy as np
import random
import matplotlib.pyplot as plt

# ── Simulation Parameters ─────────────────────────────────────────────────────

CAR_ARRIVAL_PROB_NS = 0.4   # arrival probability for NS road per time step
CAR_ARRIVAL_PROB_EW = 0.3   # arrival probability for EW road per time step
MAX_CARS            = 10    # max cars that can queue on one road
CARS_LEAVE          = 2     # cars that depart per step when light is green
SWITCH_PENALTY      = -1    # small penalty added when light is switched

# ── Q-Learning Parameters ─────────────────────────────────────────────────────

ALPHA     = 0.1
GAMMA     = 0.9
EPSILON   = 1.0
EPS_MIN   = 0.05
EPS_DECAY = 0.995
EPISODES  = 5000
STEPS     = 60

# ── Helpers ───────────────────────────────────────────────────────────────────

def bucket(n):
if n <= 2: return 0   # low
if n <= 5: return 1   # medium
return 2              # high

def get_state(ns, ew, green):
return (bucket(ns), bucket(ew), green)

# ── Simulation Step ───────────────────────────────────────────────────────────

def step(ns, ew, green, action):
switched = 0
if action == 1:
green   = 1 - green
switched = 1

```
if green == 0:
    ns = max(0, ns - CARS_LEAVE)
else:
    ew = max(0, ew - CARS_LEAVE)

if random.random() < CAR_ARRIVAL_PROB_NS:
    ns = min(MAX_CARS, ns + 1)
if random.random() < CAR_ARRIVAL_PROB_EW:
    ew = min(MAX_CARS, ew + 1)

reward = -(ns + ew) + (SWITCH_PENALTY * switched)
return ns, ew, green, reward
```

# ── Fixed Timer Baseline ──────────────────────────────────────────────────────

def run_fixed(switch_every=6, episodes=EPISODES):
wait_per_ep = []
for _ in range(episodes):
ns, ew, green = 0, 0, 0
total = 0
for t in range(STEPS):
action = 1 if (t > 0 and t % switch_every == 0) else 0
ns, ew, green, _ = step(ns, ew, green, action)
total += ns + ew
wait_per_ep.append(total / STEPS)
return wait_per_ep

# ── Random Policy Baseline ────────────────────────────────────────────────────

def run_random(episodes=EPISODES):
wait_per_ep = []
for _ in range(episodes):
ns, ew, green = 0, 0, 0
total = 0
for _ in range(STEPS):
ns, ew, green, _ = step(ns, ew, green, random.randint(0, 1))
total += ns + ew
wait_per_ep.append(total / STEPS)
return wait_per_ep

# ── Q-Learning Training ───────────────────────────────────────────────────────

Q       = np.zeros((3, 3, 2, 2))
epsilon = EPSILON
rl_wait_per_ep = []

for ep in range(EPISODES):
ns, ew, green = 0, 0, 0
total_wait = 0

```
for t in range(STEPS):
    state = get_state(ns, ew, green)

    if random.random() < epsilon:
        action = random.randint(0, 1)
    else:
        action = np.argmax(Q[state])

    ns, ew, green, reward = step(ns, ew, green, action)
    total_wait += ns + ew

    next_state = get_state(ns, ew, green)
    Q[state][action] += ALPHA * (
        reward + GAMMA * np.max(Q[next_state]) - Q[state][action]
    )

epsilon = max(EPS_MIN, epsilon * EPS_DECAY)
rl_wait_per_ep.append(total_wait / STEPS)
```

# ── Results ───────────────────────────────────────────────────────────────────

fixed_wait  = run_fixed()
random_wait = run_random()

last = 500
avg_rl     = np.mean(rl_wait_per_ep[-last:])
avg_fixed  = np.mean(fixed_wait[-last:])
avg_random = np.mean(random_wait[-last:])

print(”=” * 50)
print(”         FINAL EVALUATION (last 500 episodes)”)
print(”=” * 50)
print(f”  RL Agent       avg cars waiting: {avg_rl:.3f}”)
print(f”  Fixed Timer    avg cars waiting: {avg_fixed:.3f}”)
print(f”  Random Policy  avg cars waiting: {avg_random:.3f}”)
print(f”\n  RL vs Fixed  improvement: {((avg_fixed  - avg_rl) / avg_fixed)  * 100:.1f}%”)
print(f”  RL vs Random improvement: {((avg_random - avg_rl) / avg_random) * 100:.1f}%”)
print(”=” * 50)

# ── Learned Policy Table ──────────────────────────────────────────────────────

bucket_labels = [“Low(0-2)”, “Med(3-5)”, “High(6+)”]
green_labels  = [“NS Green”, “EW Green”]
print(”\nLearned Policy (0=Keep, 1=Switch):”)
print(f”{‘NS\EW’:<12}”, end=””)
for el in bucket_labels:
print(f”{el:<12}”, end=””)
print()
for g, gl in enumerate(green_labels):
print(f”\n  [{gl}]”)
for ns_b in range(3):
print(f”  {bucket_labels[ns_b]:<12}”, end=””)
for ew_b in range(3):
a = np.argmax(Q[ns_b, ew_b, g])
print(f”{‘Switch’:<12}” if a == 1 else f”{‘Keep’:<12}”, end=””)
print()

# ── Plots ─────────────────────────────────────────────────────────────────────

w = 100
smooth = lambda x: np.convolve(x, np.ones(w)/w, mode=‘valid’)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Learning curve

axes[0].plot(smooth(rl_wait_per_ep), color=‘steelblue’, linewidth=1.5, label=‘RL Agent’)
axes[0].axhline(avg_fixed,  color=‘tomato’,      linestyle=’–’, linewidth=1.5, label=f’Fixed Timer ({avg_fixed:.2f})’)
axes[0].axhline(avg_random, color=‘mediumseagreen’, linestyle=’:’, linewidth=1.5, label=f’Random ({avg_random:.2f})’)
axes[0].set_xlabel(‘Episode’)
axes[0].set_ylabel(‘Avg Cars Waiting per Step’)
axes[0].set_title(‘Learning Curve: RL Agent vs Baselines’)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Bar chart final comparison

labels = [‘RL Agent’, ‘Fixed Timer’, ‘Random Policy’]
vals   = [avg_rl, avg_fixed, avg_random]
colors = [‘steelblue’, ‘tomato’, ‘mediumseagreen’]
bars   = axes[1].bar(labels, vals, color=colors, width=0.5, edgecolor=‘black’, linewidth=0.7)
for bar, val in zip(bars, vals):
axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
f’{val:.2f}’, ha=‘center’, va=‘bottom’, fontsize=11)
axes[1].set_ylabel(‘Avg Cars Waiting per Step’)
axes[1].set_title(‘Final Performance Comparison’)
axes[1].set_ylim(0, max(vals) * 1.2)
axes[1].grid(True, alpha=0.3, axis=‘y’)

plt.tight_layout()
plt.savefig(‘results.png’, dpi=150)
plt.show()
print(”\nPlots saved to results.png”)