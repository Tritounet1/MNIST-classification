import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# 1. Préparation des données

transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
)
# transforme les images en Tensor et les normalise (passe les valeurs entre 0 et 1)

trainset = torchvision.datasets.MNIST(
    root="./data", train=True, download=True, transform=transform
)
# permet de charger les données d'entrainement
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)
# permet de charger les données d'entrainement en plusieurs batch de taille 64 et mélange les données

testset = torchvision.datasets.MNIST(
    root="./data", train=False, download=True, transform=transform
)
# permet de charger les données de test
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)
# permet de charger les données de test en plusieurs batch de taille 64

# découpés les données en batches permet de stabiliser et accélérer l’apprentissage
# https://wiki.cloudfactory.com/docs/mp-wiki/training-parameters/everything-you-need-to-know-about-batches-in-machine-learning

# 2. Définition du modèle


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
        self.relu = nn.ReLU()
        # permet de rajouter de la non-linéarité, transforme tout les nombres négatifs en 0 (x > 0, x = 0), pour éviter d'avoir des gradients nul
        self.softmax = nn.LogSoftmax(dim=1)
        # permet de transformer les résultats en proba pour chaque classe

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return self.softmax(x)


model = Net()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# pertmet de choisir le "device" ou les tensors seront enregistrés (processeur ou carte graphique)
model.to(device)


# 3. Fonction de perte et optimiseur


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


# 6. Visualisation de la courbe de perte


plt.plot(train_losses, label="Perte d'entraînement")
plt.xlabel("Époque")
plt.ylabel("Perte")
plt.legend()
plt.show()


# 7. Prédiction sur une image du test set


import random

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
