import torch.nn as nn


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
