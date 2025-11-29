import torch
import numpy as np
class Generator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.nn = torch.nn.Sequential(
            torch.nn.ConvTranspose2d(512, 1024, 4, 2, 1, bias = False),
            torch.nn.BatchNorm2d(1024),
            torch.nn.ReLU(inplace=True),

            torch.nn.ConvTranspose2d(1024, 512, 4, 2, 1, bias = False),
            torch.nn.BatchNorm2d(512),
            torch.nn.ReLU(inplace=True),

            torch.nn.ConvTranspose2d(512, 256, 4, 2, 1, bias = False),
            torch.nn.BatchNorm2d(256),
            torch.nn.ReLU(inplace=True),

            torch.nn.ConvTranspose2d(256, 128, 4, 2, 1, bias = False),
            torch.nn.BatchNorm2d(128),
            torch.nn.ReLU(inplace=True),

            torch.nn.ConvTranspose2d(128, 64, 4, 2, 1, bias = False),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(inplace=True),

            torch.nn.ConvTranspose2d(64, 32, 4, 2, 1, bias = False),
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(inplace=True),

            torch.nn.ConvTranspose2d(32, 3, 4, 2, 1, bias = False),
            torch.nn.Tanh()
        )

    def forward(self, data):
        return self.nn(data) / 2 + 0.5

class Discriminor(torch.nn.Module):
    def __init__(self, size, channels, depth):
        super().__init__()

        cin,cout = channels, size//2

        self.nn1 = torch.nn.ModuleList()

        for i in range(depth):
            a = torch.nn.utils.spectral_norm(torch.nn.Conv2d(cin,cout,4,2,1,bias=False))
            b = torch.nn.LeakyReLU(0.2,inplace=True)
            cin,cout = cout,cout*2
            self.nn1.append(a)
            self.nn1.append(b)

        self.nn2 = torch.nn.Sequential(
            torch.nn.utils.spectral_norm(torch.nn.Conv2d(cin,2,4,1,0,bias=False)),
            torch.nn.Flatten()
        )

    def forward(self, data):
        data = data * 2 - 1
        for layer in self.nn1:
            data = layer(data)
        return self.nn2(data)
