import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

def generate_traffic(num_packets=200):
    traffic = []
    for _ in range(num_packets):
        is_ddos = random.choice([0]*8 + [1]*2)  # 20% DDoS
        packet_size = random.randint(40, 1500) if not is_ddos else random.randint(1000, 1500)
        duration = random.randint(1, 50) if not is_ddos else random.randint(1, 5)
        traffic.append([packet_size, duration, is_ddos])
    return np.array(traffic)

data = generate_traffic()
X = data[:, :2]
y = data[:, 2]

model = RandomForestClassifier(n_estimators=50)
model.fit(X, y)

test_data = generate_traffic(100)
X_test = test_data[:, :2]
y_test = test_data[:, 2]
predictions = model.predict(X_test)

packet_sizes = X_test[:,0]
durations = X_test[:,1]
normal_count = sum(predictions==0)
ddos_count = sum(predictions==1)

colors = ['green' if p==0 else 'red' for p in predictions]
plt.figure(figsize=(8,6))
plt.scatter(packet_sizes, durations, c=colors, s=100, alpha=0.6, edgecolors='k')
plt.xlabel('Packet Size (bytes)')
plt.ylabel('Flow Duration (ms)')
plt.title('Scatter: DDoS Detection')
for i, pred in enumerate(predictions):
    if pred == 1:
        plt.text(packet_sizes[i]+5, durations[i]+0.5, "DDoS", fontsize=8, color='red')
plt.grid(True)
plt.show()

plt.figure(figsize=(6,6))
plt.bar(['Normal Traffic', 'DDoS Traffic'], [normal_count, ddos_count], color=['green','red'])
plt.title('Bar Graph: Number of Packets')
plt.ylabel('Count')
plt.show()

plt.figure(figsize=(8,6))
plt.hist(packet_sizes[predictions==0], bins=20, alpha=0.7, color='green', label='Normal')
plt.hist(packet_sizes[predictions==1], bins=20, alpha=0.7, color='red', label='DDoS')
plt.title('Histogram: Packet Size Distribution')
plt.xlabel('Packet Size (bytes)')
plt.ylabel('Frequency')
plt.legend()
plt.show()

plt.figure(figsize=(8,6))
plt.plot(range(len(durations)), durations, color='blue', marker='o', linestyle='-', alpha=0.7)
plt.title('Line Graph: Flow Duration over Packets')
plt.xlabel('Packet Index')
plt.ylabel('Flow Duration (ms)')
plt.grid(True)
plt.show()
