import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms


def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device


def mnist_dataset():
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
    return trainloader, testloader
