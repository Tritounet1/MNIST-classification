import random

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from src.model import Net
from src.utils import get_device, mnist_dataset

# Préparation des données
trainloader, testloader = mnist_dataset()

# Définition du modèle
model = Net()

# Configuration du device
device = get_device()
model.to(device)

# Fonction de perte et optimiseur
# NLLLoss:
# Optimiser Adam:
criterion = nn.NLLLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# 4. Entraînement


epochs = 5
train_losses = []

for epoch in range(epochs):
    running_loss = 0.0
    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(trainloader)
    train_losses.append(avg_loss)
    print(f"Époque [{epoch + 1}/{epochs}] - Perte moyenne: {avg_loss:.4f}")


# 5. Évaluation sur le jeu de test


correct = 0
total = 0
model.eval()

with torch.no_grad():
    for images, labels in testloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"\nPrécision sur le test set : {accuracy:.2f}%")


"""
# 6. Visualisation de la courbe de perte

plt.plot(train_losses, label="Perte d'entraînement")
plt.xlabel("Époque")
plt.ylabel("Perte")
plt.legend()
plt.show()
"""


# 7. Prédiction sur une image du test set

# On prend un batch du test set
dataiter = iter(testloader)
images, labels = next(dataiter)

# Choisir une image au hasard dans le batch
idx = random.randint(0, len(images) - 1)
img = images[idx]
label = labels[idx]

# Passer au bon device
img_device = img.unsqueeze(0).to(device)

# Prédire
model.eval()
with torch.no_grad():
    output = model(img_device)
    _, predicted = torch.max(output, 1)

# Récupérer les résultats
predicted_label = predicted.item()
true_label = label.item()

# Afficher l'image
plt.imshow(img.squeeze(), cmap="gray")
plt.title(f"Vérité : {true_label} | Prédiction : {predicted_label}")
plt.axis("off")
plt.show()
