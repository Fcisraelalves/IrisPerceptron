from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import torch
import torch.nn as nn
import torch.optim as optim

class IrisClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_layer = nn.Linear(4, 3)

    def forward(self, x):
        z = self.linear_layer(x)
        return z

iris = load_iris()
data, target = iris['data'], iris['target']
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data, target)

X_train, X_test, y_train, y_test = train_test_split(scaled_data, target, test_size=0.2, random_state=0)

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

model = IrisClassifier()
loss_function = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

epochs = 1000
for epoch in range(epochs):
    optimizer.zero_grad()
    predicts = model(X_train)
    error = loss_function(predicts, y_train)
    error.backward()
    optimizer.step()

    if (epoch % 20 == 0):
        print(f"Epoch {epoch} | Error: {error.item():.4f}")

model.eval()

with torch.no_grad():
    outputs = model(X_test)

    predictions = torch.argmax(outputs, dim=1)

y_true = y_test.numpy()
y_pred = predictions.numpy()

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=iris.target_names))